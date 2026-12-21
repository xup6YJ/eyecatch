"""
Pipeline v3.1（最終版本，預設；PIPELINE_VERSION 可切換）— COCO 多隻動物：輪廓 / 眼睛分割 → 雙眼距離、兩隻動物右眼距離
(各元件的選擇依據見 README §7；右欄為對應章節)

  影像
   ├─ YOLO11x-seg (conf 0.25, 只取目標物種)            → 動物 bbox                     §7.1
   │    └─ SAM 2.1-L (bbox prompt)                     → 動物輪廓 mask  [第 2 題]       §7.1
   └─ ViTPose++-H AP-10K head (輸入 YOLO bbox)          → L/R 眼、鼻 keypoint + score   §7.2.1
        ├─ 可量測性閘門: 雙眼 kp≥0.5、鼻 kp≥0.5、IOD≥20px（v3 為 15px）、正面度≥0.9、雙眼在自身輪廓內；
        │    20–30px 標「中」、≥30px 標「高」可信度   §7.2.3
        └─ SAM 2.1-L (kp 正點 + 半邊長 = 物種先驗·IOD 的方框, multimask)
                                                        → 眼睛 mask / bbox [第 2 題]    §7.2.2、§7.2.4
              └─ 眼睛中心 = keypoint 與 mask 質心 (兩者並報、絕不混用)
                   → 每隻雙眼距離 IOD [第 3 題]、任兩隻右眼距離 R–R [第 4 題]
  驗證: 水平翻轉一致性 (精密度; 鏡像後解剖學左右互換) / COCO GT mask IoU (僅 val)

左右一律為「動物自身的解剖學左右」(正面朝鏡頭時, 右眼在畫面左側)。

用法:
  python pipeline.py --all                      # SPECIES 的 val2017 + train2017 (≥2 隻) 全部, 可中斷續跑
  python pipeline.py 39769 263463               # 指定 COCO image id
  環境變數: SPECIES=cat|sheep|...  REFINE=1/0 (SAM2 輪廓精修)  FLIP=1/0 (翻轉驗證)
            PIPELINE_VERSION=v3.1|v3|v3.2|v4 (參數組合, 見下方「版本」)

程式結構（由上而下）:
  設定與版本參數 → 載入模型（import 時執行）→ 各階段 detect / contour / keypoints / gate / eye_masks
  → process()（單張推論）→ measure()（像素距離）→ flip_check() / gt_iou()（驗證）→ draw()（視覺化）
  → run()（單張 COCO 圖的完整流程 + 存檔）→ __main__（批次）
其他入口: api/main.py（REST API）、tools/run_folder.py（任意資料夾）都呼叫 process() → measure()，
          再由 metric.py 加上毫米估計；本檔自己的批次只輸出像素（毫米的驗證另見 README §7.3）。
"""
import os, sys, json, glob, time
import numpy as np, torch, cv2
from PIL import Image
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment
from transformers import AutoImageProcessor, VitPoseForPoseEstimation
from ultralytics import YOLO
from ultralytics.models.sam.predict import SAM2Predictor

# ---------------- 設定（環境變數）----------------
ROOT = os.path.dirname(os.path.abspath(__file__))
DEV = "cuda"                                            # 只支援 GPU（api/main.py 啟動時會先檢查）
SPECIES = os.environ.get("SPECIES", "cat")              # 目標物種：決定 YOLO 類別、COCO 類別與眼睛方框大小
REFINE = os.environ.get("REFINE", "1") == "1"           # 1 = 以 SAM 2.1 精修 YOLO 的輪廓
FLIP = os.environ.get("FLIP", "1") == "1"               # 1 = 批次模式另跑水平翻轉一致性（推論時間 ×2，不影響量測結果）

# COCO 的類別 id（評估輪廓、計算 n_gt 用）
COCO_CAT_ID = {"bird": 16, "cat": 17, "dog": 18, "horse": 19, "sheep": 20, "cow": 21,
               "elephant": 22, "bear": 23, "zebra": 24, "giraffe": 25}
EYE_BOX_PRIOR = {"cat": 0.20, "sheep": 0.10}           # 眼睛 prompt 方框半邊長 / IOD (README §7.2.2); 其他物種用 0.15
EYE_HALF = EYE_BOX_PRIOR.get(SPECIES, 0.15)
DET_CONF = 0.25                                         # README §7.1（表 15）
REFINE_MIN_IOU = 0.5                                    # SAM2 輪廓須與 YOLO mask 一致, 否則退回 YOLO mask
G_SCORE, G_NOSE, G_RES, G_FRONTAL = 0.5, 0.5, 15.0, 0.9  # README §7.2.3；G_RES 15 為 v3，v3.1 改 20（見下）
IN_MASK_R, EYE_AREA_CAP = 0.15, 1.2                     # 眼在自身輪廓內的容許半徑 (×IOD)、眼睛 mask 面積上限 (×提示框)
# 版本（README §7.2.3、§7.2.4）：
#   v3   = 最終測試前凍結的版本（最小 IOD 15 px）
#   v4   = 實驗：3 個參數改成開發資料最佳值 → 新增的小臉精密度差，未採用
#   v3.1 = 預設（最終版本）：v3 + 最小 IOD 20 px（COCO train 翻轉一致性分組分析）+ 依 IOD 的可信度標記
#   v3.2 = 實驗（未採用，README §7.2.4）：v3.1 + 輪廓內半徑 0.28（COCO/AP-10K OKS 換算）+ 眼睛 mask 以 SAM 標準選法（取預測分數最高）
VERSION = os.environ.get("PIPELINE_VERSION", "v3.1")
CONF_TIERS = None
EYE_SELECT = "rule"                                     # rule = 含 kp、面積 ≤ EYE_AREA_CAP × 方框、取最高分；sam = 只取最高分
if VERSION in ("v3.1", "v3.2"):
    G_RES = 20.0
    # (IOD 下限 px, 標籤, COCO train 上的左右錯置率, 翻轉 IOD 差中位) —— README §7.2.3 表 22
    CONF_TIERS = [(30.0, "high", 0.005, 0.021), (20.0, "medium", 0.022, 0.032)]
if VERSION == "v3.2":
    # 可信度分級同 v3.1，但改用 SAM 選法後以 v3.2 自己在 COCO train 的翻轉一致性重新統計（README §7.2.4）
    CONF_TIERS = [(30.0, "high", 0.013, 0.021), (20.0, "medium", 0.056, 0.032)]
    IN_MASK_R = 0.28      # OKS：眼睛 σ = 0.025（COCO、AP-10K），KS = 0.5 時容許 0.059·√面積 ≈ 0.28·IOD（README §7.2.4）
    EYE_SELECT = "sam"    # Segment Anything 的標準做法：多個候選取預測 IoU 分數最高者（README §7.2.4）
elif VERSION == "v4":
    G_RES = 10.0          # 最小 IOD：Animal-Pose 貓縮小影像的配對比較，質心誤差 ≤ 原解析度 ×1.5 的最小值
    IN_MASK_R = 0.32      # 正確 keypoint 誤差 / IOD 的第 99 百分位（Animal-Pose 貓）
    EYE_AREA_CAP = 2.0    # Animal-Pose 貓上 NME 最低，CV 最常選中
AP10K_L, AP10K_R, AP10K_NOSE = 0, 1, 2                 # AP-10K keypoint 索引：0 左眼、1 右眼、2 鼻（解剖學左右）
DEFS = ("kp", "centroid")                               # 兩種眼睛中心：ViTPose keypoint / SAM 眼睛 mask 質心（並報、不混用）

# 輸出位置：outputs/<版本>_<物種>/json（每張一份報告）、vis（視覺化）
OUT = os.path.join(ROOT, "outputs", f"{VERSION}_{SPECIES}")
OUT_JSON, OUT_VIS = os.path.join(OUT, "json"), os.path.join(OUT, "vis")
for d in (OUT_JSON, OUT_VIS):
    os.makedirs(d, exist_ok=True)
# COCO 圖片所在資料夾（由 scripts/prepare_coco.sh 下載；只有 ≥2 隻目標物種的圖）
IMG_DIRS = {"val2017": [os.path.join(ROOT, "data/coco/val_ge2")],
            "train2017": [os.path.join(ROOT, f"data/coco/train_{SPECIES}"), os.path.join(ROOT, "data/coco/train_sel")]}

# ---------------- data & models ----------------
_COCO = {}                                              # split → COCO 物件（標註檔很大，只載入一次）


def coco_split(split):
    """載入並快取 COCO 標註（僅 run() 使用；API 與 run_folder 不需要 COCO）"""
    if split not in _COCO:
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            _COCO[split] = COCO(os.path.join(ROOT, f"data/coco/annotations/instances_{split}.json"))
    return _COCO[split]


# 三個模型在 import 時就載入到 GPU（約數十秒）；之後所有函式共用這幾個全域物件
yolo = YOLO(os.path.join(ROOT, "models/yolo11x-seg.pt"))                       # 偵測 + 初步輪廓
YOLO_CLS = [k for k, v in yolo.names.items() if v == SPECIES][0]               # 目標物種在 YOLO 的類別 id
# ViTPose++-H + AP-10K 動物頭（由 easy_ViTPose 權重轉成 transformers 格式；README §7.2.1）
pose_proc = AutoImageProcessor.from_pretrained(os.path.join(ROOT, "models/vitpose-h-ap10k-hf"))
pose_net = VitPoseForPoseEstimation.from_pretrained(os.path.join(ROOT, "models/vitpose-h-ap10k-hf")).to(DEV).eval()
# SAM 2.1-L：輪廓精修與眼睛分割共用。注意它是「有狀態」的：set_image() 把影像特徵存在 sam2.features，
# 同一時間只能處理一張圖 → API 以 lock 讓推論一次一個（api/main.py 的 _lock）
sam2 = SAM2Predictor(overrides=dict(model=os.path.join(ROOT, "models/sam2.1_l.pt"), imgsz=1024, save=False,
                                    verbose=False, conf=0.0))


def dist(p, q):
    """兩點的歐氏距離（px）"""
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def mask_box(m):
    """mask → 外接框 [x0, y0, x1, y1]（x1、y1 為不含端點）"""
    ys, xs = np.where(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


# ---------------- stages ----------------
def detect(bgr):
    """Stage 1: YOLO11x-seg -> 目標物種 bbox (+ YOLO 自身 mask, REFINE=0 時作為輪廓)

    回傳 animals：每隻一個 dict（det_score、box [x0,y0,x1,y1]、mask），之後各階段都往這個 dict 加欄位。
    """
    H, W = bgr.shape[:2]
    # classes 只留目標物種；retina_masks=True 讓 mask 在原圖解析度產生（否則是推論解析度的 mask 再放大，邊緣較粗）
    r = yolo.predict(bgr, conf=DET_CONF, classes=[YOLO_CLS], retina_masks=True, verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    boxes = r.boxes.xyxy.cpu().numpy(); conf = r.boxes.conf.cpu().numpy()
    # mask 可能因 padding 比原圖大，裁回 H×W
    masks = r.masks.data.cpu().numpy().astype(bool)[:, :H, :W] if r.masks is not None else [None] * len(boxes)
    animals = [dict(det_score=float(c), box=[float(v) for v in b], mask=m) for b, c, m in zip(boxes, conf, masks)]
    animals.sort(key=lambda a: a["box"][0])                       # 由左至右編號
    return animals


@torch.no_grad()
def contour(animals, H, W):
    """Stage 1b: SAM 2.1 以 YOLO bbox 為 prompt 精修輪廓 (sam2 已 set_image)

    就地修改 animals：mask 換成 SAM 的結果（或保留 YOLO 的），並記錄 mask_src、refine_iou_vs_yolo。
    """
    if not animals or not REFINE:
        return
    # 所有動物的 bbox 一次送進 SAM（批次），共用 process() 裡算好的影像特徵 sam2.features
    m, _ = sam2.inference_features(sam2.features, src_shape=(H, W), bboxes=[a["box"] for a in animals])
    for a, mk in zip(animals, m.cpu().numpy().astype(bool)):
        # 精修檢查: SAM2 可能選到框內更顯眼的其他物體 (例: 圓形框架) → 與 YOLO mask IoU < 0.5 則不採用
        iou = (mk & a["mask"]).sum() / max(1, (mk | a["mask"]).sum()) if a["mask"] is not None else 1.0
        a["refine_iou_vs_yolo"] = float(iou)
        if mk.any() and iou >= REFINE_MIN_IOU:
            a["mask"], a["mask_src"] = mk, "sam2"
        else:
            a["mask_src"] = "yolo (refine rejected)" if mk.any() else "yolo"


@torch.no_grad()
def keypoints(img, animals):
    """Stage 2: ViTPose AP-10K (輸入 YOLO bbox, COCO xywh)

    top-down 姿態估計：每隻依自己的 bbox 裁切後估 17 個 keypoint，這裡只取左眼、右眼、鼻。
    就地加入 a["eyes"][left|right] = {kp: [x, y], kp_score}、a["nose"]。
    注意：kp_score 不代表眼睛看得到（看不到的眼睛也常給高分），所以另需 gate() 的正面度檢查。
    """
    if not animals:
        return
    # transformers 的 ViTPose 要 COCO 格式 [x, y, w, h]；外層 list 代表「一張圖」，裡面是這張圖的所有框
    boxes = [[[a["box"][0], a["box"][1], a["box"][2] - a["box"][0], a["box"][3] - a["box"][1]] for a in animals]]
    inp = pose_proc(img, boxes=boxes, return_tensors="pt").to(DEV)
    res = pose_proc.post_process_pose_estimation(pose_net(**inp), boxes=boxes)[0]   # [0] = 第一張（唯一一張）圖
    for a, r in zip(animals, res):
        kp, sc = r["keypoints"].cpu().numpy(), r["scores"].cpu().numpy()          # 已換回原圖座標
        a["eyes"] = {s: dict(kp=kp[i].tolist(), kp_score=float(sc[i])) for s, i in (("left", AP10K_L), ("right", AP10K_R))}
        a["nose"] = dict(kp=kp[AP10K_NOSE].tolist(), kp_score=float(sc[AP10K_NOSE]))


def inside(mask, p, r):
    """點 p 是否落在 mask 以半徑 r 膨脹後的範圍內

    實作上不真的膨脹 mask：只看以 p 為中心、邊長 2r+1 的正方形內有沒有任何 mask 像素（較快）。
    """
    H, W = mask.shape
    x, y = int(round(p[0])), int(round(p[1]))
    x0, x1, y0, y1 = max(0, x - r), min(W, x + r + 1), max(0, y - r), min(H, y + r + 1)
    return bool(x0 < x1 and y0 < y1 and mask[y0:y1, x0:x1].any())          # 前兩項：點在圖外時方框為空


def gate(a):
    """可量測性閘門 (只用單次推論資訊)

    五項全過才 measurable=True（README §7.2.3）。只用 keypoint 判斷，在眼睛分割之前執行。
    沒過的動物仍會分割眼睛、算距離（供參考與分析），由 measurable 標記是否採用。
    """
    L, R, N = a["eyes"]["left"], a["eyes"]["right"], a["nose"]
    iod = dist(L["kp"], R["kp"])                                # 以 keypoint 算的雙眼距離（閘門一律用 kp）
    r = max(3, int(IN_MASK_R * iod))                            # 「眼在自身輪廓內」的容許半徑，至少 3 px
    # 正面度 = IOD / 平均眼鼻距：轉頭時 IOD 的投影縮短（≈ cos θ），眼鼻距變化較小 → 比值變小
    fr = iod / max(1e-6, np.mean([dist(L["kp"], N["kp"]), dist(R["kp"], N["kp"])]))
    checks = dict(eye_score=bool(min(L["kp_score"], R["kp_score"]) >= G_SCORE),   # 雙眼 keypoint 分數
                  nose_score=bool(N["kp_score"] >= G_NOSE),                         # 鼻子分數（正面度要用鼻子）
                  resolution=bool(iod >= G_RES),                                    # 臉太小時左右眼容易錯置
                  frontal=bool(fr >= G_FRONTAL),                                    # 側臉：一眼可能被遮住
                  # 眼睛須落在自己的輪廓內 (防止前景動物的眼睛被點到後方另一隻的臉上)
                  eyes_in_own_mask=inside(a["mask"], L["kp"], r) and inside(a["mask"], R["kp"], r))
    a["frontal_ratio"] = float(fr)
    a["gate_checks"] = checks
    a["measurable"] = all(checks.values())


@torch.no_grad()
def eye_masks(animals, H, W):
    """Stage 3: SAM 2.1 眼睛分割; prompt = kp 正點 + 半邊長 EYE_HALF·IOD_kp 方框; multimask 取合規中分數最高

    就地加入 a["eyes"][s] 的 mask、centroid（質心）、eye_box 等；選不到 mask 時沒有 centroid。
    """
    # 1. 為每隻眼睛準備 prompt：方框大小跟著這隻的 IOD 縮放（臉大框就大），最小半邊長 3 px
    prm = []                                    # (動物, 左/右, 方框, 正點)
    for a in animals:
        half = max(3.0, EYE_HALF * dist(a["eyes"]["left"]["kp"], a["eyes"]["right"]["kp"]))
        for s in ("left", "right"):
            x, y = a["eyes"][s]["kp"]
            box = [max(0, x - half), max(0, y - half), min(W - 1, x + half), min(H - 1, y + half)]   # 裁在圖內
            a["eyes"][s]["prompt_box"] = box
            prm.append((a, s, box, [x, y]))
    if not prm:
        return
    # 2. 所有眼睛一次送進 SAM（共用 sam2.features）；label 1 = 正點（「這點在目標內」）
    #    multimask_output=True：每個 prompt 回傳 3 個候選，對應不同範圍（例如瞳孔 / 眼睛 / 整個眼區；順序不保證）
    m, b = sam2.inference_features(sam2.features, src_shape=(H, W), bboxes=[p[2] for p in prm],
                                   points=[[p[3]] for p in prm], labels=[[1] for _ in prm], multimask_output=True)
    # ms: [眼睛數, 3 候選, H, W]；sc: 每個候選的 SAM 預測分數（b 的第 5 欄）
    ms = m.cpu().numpy().reshape(len(prm), 3, H, W); sc = b[:, 4].cpu().numpy().reshape(len(prm), 3)
    # 3. 每隻眼睛從 3 個候選挑一個
    for n, (a, s, box, (x, y)) in enumerate(prm):
        e = a["eyes"][s]
        area_box = (box[2] - box[0]) * (box[3] - box[1])
        xi, yi = min(W - 1, max(0, int(round(x)))), min(H - 1, max(0, int(round(y))))   # kp 的整數像素位置
        best, bs = None, -1
        for k in range(3):
            mk = ms[n, k]
            ar = mk.sum()
            if ar == 0:
                continue
            # v3.1 的經驗法則（EYE_SELECT="rule"）：候選必須包含 keypoint，且面積 ≤ 1.2 倍方框
            # → 排除「蓋住整個眼區或兩眼」的大 mask；v3.2 的 "sam" 不做這步，直接取最高分
            if EYE_SELECT == "rule" and (ar > EYE_AREA_CAP * area_box or not mk[yi, xi]):
                continue
            if sc[n, k] > bs:                   # 合規候選中取 SAM 分數最高者
                best, bs = mk, float(sc[n, k])
        if best is not None:
            ys, xs = np.where(best)             # 質心 = mask 所有像素座標的平均（亞像素）
            e.update(mask=best, mask_score=bs, mask_area=int(best.sum()), eye_box=mask_box(best), eye_box_src="mask",
                     centroid=[float(xs.mean()), float(ys.mean())])
            e["centroid_kp_offset_px"] = dist(e["centroid"], e["kp"])
        else:                                   # fallback: 眼睛框用 prompt 方框; 無 centroid (不混用)
            e.update(eye_box=[int(v) for v in box], eye_box_src="prompt")


def process(bgr):
    """單張推論（不含距離計算）：BGR 影像 → animals（每隻的輪廓、keypoint、閘門結果、眼睛 mask 與質心）

    呼叫者：run()（COCO 批次）、api/main.py、tools/run_folder.py；之後接 measure() 算距離。
    非執行緒安全：共用全域的 sam2（見上方模型載入處的說明）。
    """
    H, W = bgr.shape[:2]
    animals = detect(bgr)                       # 1. 偵測（由左到右編號）
    if animals:                                 # 沒偵測到就不跑 SAM / ViTPose
        sam2.set_image(bgr)                     #    SAM 影像特徵只算一次，輪廓與眼睛分割共用
        contour(animals, H, W)                  # 2. 輪廓精修
        keypoints(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), animals)   # 3. 眼鼻 keypoint（ViTPose 吃 RGB）
        for a in animals:
            gate(a)                             # 4. 可量測性閘門
        eye_masks(animals, H, W)                # 5. 眼睛分割 → 質心
    return animals


# ---------------- measurement ----------------
def eye_pt(a, side, how):
    """取眼睛中心：how = "kp" 或 "centroid"；沒有 centroid（SAM 沒選到 mask）時回傳 None"""
    return a["eyes"][side].get(how)


def confidence(a):
    """可信度標記（僅 v3.1）：依 keypoint 雙眼距離分級；未通過閘門者為 None"""
    if not CONF_TIERS or not a["measurable"]:
        return None
    iod = dist(a["eyes"]["left"]["kp"], a["eyes"]["right"]["kp"])
    for lo, tag, *_ in CONF_TIERS:
        if iod >= lo:
            return tag
    return None


def min_conf(c1, c2):
    """一對動物的可信度 = 兩隻中較低者；任一隻為 None 則為 None"""
    order = [t[1] for t in CONF_TIERS] if CONF_TIERS else []        # ["high", "medium"]，索引越大越低
    if c1 is None or c2 is None:
        return None
    return order[max(order.index(c1), order.index(c2))]


def measure(animals):
    """每個量以兩種眼睛中心各算一次; 缺任一點即為 None。measurable = 通過閘門。

    回傳 (per, pairs)，單位都是像素（毫米由 metric.add_mm() 另外加上）：
      per[i]  = 第 3 題：每隻的雙眼距離 IOD_{kp,centroid}_px（另附除以 bbox 對角線的正規化值）
      pairs   = 第 4 題：任兩隻 (i < j) 的右眼距離 RR_{kp,centroid}_px
    不看閘門也照算：是否採用由 measurable / both_measurable 決定。
    """
    # 第 3 題：每隻的雙眼距離
    per = []
    for i, a in enumerate(animals):
        x0, y0, x1, y1 = a["box"]
        rec = dict(animal=i, measurable=a["measurable"], confidence=confidence(a))
        for how in DEFS:
            L, R = eye_pt(a, "left", how), eye_pt(a, "right", how)
            d = dist(L, R) if L and R else None
            rec[f"IOD_{how}_px"] = d
            rec[f"IOD_{how}_norm_bbox_diag"] = d / float(np.hypot(x1 - x0, y1 - y0)) if d else None   # 跨大小比較用
        per.append(rec)
    # 第 4 題：任兩隻的右眼距離（n 隻共 n(n−1)/2 對）
    pairs = []
    for i in range(len(animals)):
        for j in range(i + 1, len(animals)):
            pr = dict(a=i, b=j, both_measurable=animals[i]["measurable"] and animals[j]["measurable"],
                      confidence=min_conf(per[i]["confidence"], per[j]["confidence"]))
            for how in DEFS:
                p, q = eye_pt(animals[i], "right", how), eye_pt(animals[j], "right", how)
                pr[f"RR_{how}_px"] = dist(p, q) if p and q else None
            pairs.append(pr)
    return per, pairs


# ---------------- validation ----------------
def flip_check(an0, an1, W):
    """水平翻轉一致性: 以翻轉回來的輪廓 IoU 匈牙利配對; 鏡像後解剖學左右互換 →
    期望 IOD 不變、翻轉圖 L 眼 ≈ mirror(原 R 眼)、翻轉圖 R–R ≈ 原圖 L–L

    an0 = 原圖的 process() 結果，an1 = 左右翻轉圖的 process() 結果，W = 影像寬。
    只記錄原始差異，不做判斷、不修改任何量測（錯置的判定在 tools/analyze_v3.py：位置誤差 > 0.5·IOD）。
    只證明精密度（穩不穩），不證明準確度：每次都偏同一方向的模型翻轉前後仍一致。
    """
    if not an0 or not an1:
        return dict(per_animal=[], pairs=[])
    # 1. 配對兩次結果的動物：翻轉圖的輪廓鏡像回來（[:, ::-1]）後與原圖算 IoU 矩陣
    #    不能用編號配對：detect() 由左到右編號，翻轉後順序相反，偵測到的隻數也可能不同
    M = np.array([[(a["mask"] & b["mask"][:, ::-1]).sum() / max(1, (a["mask"] | b["mask"][:, ::-1]).sum())
                   for b in an1] for a in an0])
    ri, ci = linear_sum_assignment(-M)                    # 匈牙利演算法：總 IoU 最大的一對一配對（取負號變成最小化）
    match = {int(i): int(j) for i, j in zip(ri, ci) if M[i, j] > 0.5}   # IoU ≤ 0.5 視為沒配上，跳過
    mir = lambda p: [W - 1 - p[0], p[1]]                  # 點的水平鏡像座標
    out = dict(per_animal=[], pairs=[])
    # 2. 每隻：IOD 應不變；鏡像後解剖學左右互換 → 翻轉圖左眼應落在原圖右眼的鏡像位置（反之亦然）
    for i, j in match.items():
        r = dict(animal=i, flip_animal=j, mask_iou=float(M[i, j]))
        for how in DEFS:
            L0, R0, L1, R1 = (eye_pt(an0[i], "left", how), eye_pt(an0[i], "right", how),
                              eye_pt(an1[j], "left", how), eye_pt(an1[j], "right", how))
            if L0 and R0 and L1 and R1:
                d0, d1 = dist(L0, R0), dist(L1, R1)
                r[how] = dict(IOD=d0, IOD_flip=d1, IOD_rel_diff=abs(d0 - d1) / d0 if d0 > 0 else None,
                              err_Lflip_vs_mirR=dist(L1, mir(R0)), err_Rflip_vs_mirL=dist(R1, mir(L0)))
        out["per_animal"].append(r)
    # 3. 每對（兩隻都配上才算）：翻轉圖的「右眼–右眼」= 原圖的「左眼–左眼」（距離不受鏡像影響）
    for i in range(len(an0)):
        for k in range(i + 1, len(an0)):
            if i in match and k in match:
                r = dict(a=i, b=k)
                for how in DEFS:
                    p, q = eye_pt(an0[i], "left", how), eye_pt(an0[k], "left", how)
                    pf, qf = eye_pt(an1[match[i]], "right", how), eye_pt(an1[match[k]], "right", how)
                    if p and q and pf and qf:
                        LL, RRf = dist(p, q), dist(pf, qf)
                        r[how] = dict(LL_orig=LL, RR_flip=RRf, rel_diff=abs(LL - RRf) / LL if LL > 0 else None)
                out["pairs"].append(r)
    return out


def gt_iou(c, img_id, animals):
    """輪廓與 COCO ground truth 的 IoU（只在 val2017 用；YOLO 以 COCO train 訓練，train 上評估沒有意義）

    預測與 GT 以匈牙利演算法一對一配對（總 IoU 最大）；回傳每隻預測配到的 IoU。iscrowd 標註不列入。
    """
    gts = [c.annToMask(a).astype(bool) for a in c.loadAnns(c.getAnnIds(imgIds=img_id, catIds=[COCO_CAT_ID[SPECIES]], iscrowd=False))]
    if not gts or not animals:
        return []
    M = np.array([[(a["mask"] & g).sum() / max(1, (a["mask"] | g).sum()) for g in gts] for a in animals])
    ri, ci = linear_sum_assignment(-M)
    return [dict(animal=int(i), mask_iou=float(M[i, j])) for i, j in zip(ri, ci)]


# ---------------- visualization ----------------
F = lambda v: "--" if v is None else f"{v:.1f}"       # 圖上數字格式：None 顯示為 --
COLORS = [(255, 80, 80), (80, 160, 255), (80, 220, 120), (255, 200, 0), (200, 120, 255), (0, 220, 220)]


def draw(bgr, animals, per, pairs, path):
    """視覺化並存檔：輪廓（半透明 + 外框）、bbox、眼睛 mask / 框 / keypoint / 質心、IOD 與 R–R 連線

    顏色：每隻動物一色；右眼黃、左眼洋紅；未通過閘門的眼睛灰色；綠色斜十字 = 質心。
    數字標籤格式為「keypoint / 質心」(px)；IOD、R–R 只畫通過閘門者。
    """
    im = bgr.copy()
    # 1. 輪廓半透明上色（先全部上色，再畫線與文字，避免被後面的動物蓋住）
    for i, a in enumerate(animals):
        c = np.array(COLORS[i % len(COLORS)][::-1])      # COLORS 是 RGB，OpenCV 用 BGR → 反轉
        im[a["mask"]] = (0.6 * im[a["mask"]] + 0.4 * c).astype(np.uint8)
    # 2. 每隻：輪廓線、bbox、標籤（編號 / 偵測分數 / 是否可量測與可信度）、眼睛、IOD
    for i, a in enumerate(animals):
        c = COLORS[i % len(COLORS)][::-1]
        cs, _ = cv2.findContours(a["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, c, 2)
        x0, y0, x1, y1 = map(int, a["box"])
        cv2.rectangle(im, (x0, y0), (x1, y1), c, 1)
        tag = ("OK" + (f" {per[i]['confidence']}" if per[i].get("confidence") else "")) if a["measurable"] else "not measurable"
        cv2.putText(im, f"#{i} {SPECIES} {a['det_score']:.2f} [{tag}]", (x0 + 3, y0 + 16), 0, 0.5, c, 2)
        for s, e in a["eyes"].items():
            ec = (0, 255, 255) if s == "right" else (255, 0, 255)
            if not a["measurable"]:
                ec = (150, 150, 150)
            if "mask" in e:
                cs, _ = cv2.findContours(e["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cs, -1, ec, 1)
                cv2.drawMarker(im, tuple(map(int, map(round, e["centroid"]))), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 6, 1)
            bx = e["eye_box"]
            cv2.rectangle(im, (bx[0] - 1, bx[1] - 1), (bx[2] + 1, bx[3] + 1), ec, 1)
            cv2.drawMarker(im, tuple(map(int, map(round, e["kp"]))), ec, cv2.MARKER_CROSS, 8, 1)
            cv2.putText(im, s[0].upper(), (int(e["kp"][0]) - 4, int(e["kp"][1]) - 8), 0, 0.45, ec, 2)
        if a["measurable"]:
            p, q = (tuple(map(int, a["eyes"][s]["kp"])) for s in ("left", "right"))
            cv2.line(im, p, q, (255, 255, 255), 1)
            cv2.putText(im, f"IOD {F(per[i]['IOD_kp_px'])}/{F(per[i]['IOD_centroid_px'])}px",
                        ((p[0] + q[0]) // 2 - 50, (p[1] + q[1]) // 2 + 20), 0, 0.45, (255, 255, 255), 2)
    # 3. R–R 連線（兩隻都通過閘門才畫）；線畫在 keypoint 上，數字含兩種定義
    for pr in pairs:
        if not pr["both_measurable"]:
            continue
        p = tuple(map(int, animals[pr["a"]]["eyes"]["right"]["kp"]))
        q = tuple(map(int, animals[pr["b"]]["eyes"]["right"]["kp"]))
        cv2.line(im, p, q, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(im, f"R-R {F(pr['RR_kp_px'])}/{F(pr['RR_centroid_px'])}px",
                    ((p[0] + q[0]) // 2 - 50, (p[1] + q[1]) // 2 - 12), 0, 0.5, (0, 255, 255), 2)
    cv2.putText(im, "labels: keypoint/centroid  (L/R = animal's own left/right)", (5, im.shape[0] - 8), 0, 0.45,
                (255, 255, 255), 1)
    cv2.imwrite(path, im)


# ---------------- driver ----------------
def serial(a):
    """animal dict → 可存 JSON 的格式（去掉 numpy mask 陣列，只留面積；眼睛 mask 也去掉）"""
    return dict(det_score=a["det_score"], box=a["box"], mask_area=int(a["mask"].sum()),
                mask_src=a.get("mask_src", "yolo"), refine_iou_vs_yolo=a.get("refine_iou_vs_yolo"),
                frontal_ratio=a["frontal_ratio"], gate_checks=a["gate_checks"], measurable=a["measurable"],
                nose=a["nose"], eyes={s: {k: v for k, v in e.items() if k != "mask"} for s, e in a["eyes"].items()})


def rle(m):
    """mask → COCO RLE（壓縮格式），可直接給 COCOeval 算 mask AP"""
    r = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
    r["counts"] = r["counts"].decode()
    return r


def find_image(split, fn):
    """在 IMG_DIRS[split] 的幾個資料夾裡找圖片檔"""
    for d in IMG_DIRS[split]:
        if os.path.exists(os.path.join(d, fn)):
            return os.path.join(d, fn)
    raise FileNotFoundError(fn)


def run(split, img_id, save_vis=True):
    """單張 COCO 圖的完整流程：讀圖 → process() → measure() → 驗證 → 存 JSON（與視覺化），回傳報告 dict

    只輸出像素（不呼叫 metric.py）；輸出在 outputs/<版本>_<物種>/json|vis/<split>_<id>.*
    """
    c = coco_split(split)
    info = c.imgs[img_id]
    bgr = cv2.imread(find_image(split, info["file_name"]))
    H, W = bgr.shape[:2]
    t0 = time.perf_counter()
    an0 = process(bgr)
    t_main = time.perf_counter() - t0                    # 只計推論時間（不含讀圖、存檔、翻轉）
    per, pairs = measure(an0)
    # 報告：圖片資訊 + 這次用的全部參數（可追溯版本）+ 每隻結果 + 距離 + COCO 格式輸出
    rep = dict(image_id=img_id, split=split, file=info["file_name"], size=[W, H], species=SPECIES,
               config=dict(det_conf=DET_CONF, refine=REFINE, eye_half=EYE_HALF,
                           refine_min_iou=REFINE_MIN_IOU, version=VERSION, in_mask_r=IN_MASK_R, eye_area_cap=EYE_AREA_CAP,
                           confidence_tiers=CONF_TIERS, eye_select=EYE_SELECT,
                           gate=dict(eye_score=G_SCORE, nose_score=G_NOSE, min_iod_px=G_RES, frontal=G_FRONTAL,
                                     eyes_in_own_mask=True)),
               n_gt=len(c.getAnnIds(imgIds=img_id, catIds=[COCO_CAT_ID[SPECIES]], iscrowd=False)),
               animals=[serial(a) for a in an0], per_animal=per, right_eye_pairs=pairs, time_ms=1000 * t_main,
               coco_results=[dict(image_id=img_id, category_id=COCO_CAT_ID[SPECIES], score=a["det_score"],
                                  segmentation=rle(a["mask"])) for a in an0])
    if split == "val2017":                              # 分割評估只在 val (偵測/分割模型以 COCO train 訓練)
        rep["gt_mask_iou"] = gt_iou(c, img_id, an0)
    if FLIP:                                             # 翻轉一致性：多跑一次完整推論，只附加診斷資訊
        an1 = process(np.ascontiguousarray(bgr[:, ::-1]))
        rep["flip_check"] = flip_check(an0, an1, W)
    if save_vis:
        draw(bgr, an0, per, pairs, os.path.join(OUT_VIS, f"{split}_{img_id}.jpg"))
    json.dump(rep, open(os.path.join(OUT_JSON, f"{split}_{img_id}.json"), "w"), indent=1)
    return rep


# 批次入口：--all 跑 data/coco/<物種>_{val,train}2017_ids.json 的所有圖（已有 JSON 的跳過 → 可中斷續跑）；
#           或直接給 COCO image id（自動判斷屬於 val 還是 train）
if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--all":
        jobs = [(s, i) for s in ("val2017", "train2017")
                for i in json.load(open(os.path.join(ROOT, f"data/coco/{SPECIES}_{s}_ids.json")))]
        done = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(OUT_JSON, "*.json"))}
        jobs = [(s, i) for s, i in jobs if f"{s}_{i}" not in done]
    else:
        val = set(json.load(open(os.path.join(ROOT, f"data/coco/{SPECIES}_val2017_ids.json"))))
        jobs = [("val2017" if int(x) in val else "train2017", int(x)) for x in args]
    print(f"species={SPECIES} refine={REFINE} flip={FLIP} eye_half={EYE_HALF} jobs={len(jobs)} -> {OUT}")
    bar = tqdm(jobs, desc=f"pipeline {VERSION} [{SPECIES}]", unit="img", dynamic_ncols=True)
    n_fail = n_meas = 0
    for split, iid in bar:
        try:
            rep = run(split, iid)
            n_meas += sum(a["measurable"] for a in rep["animals"])
        except Exception as ex:                          # 單張失敗不中斷整批
            n_fail += 1
            tqdm.write(f"{split}/{iid} FAILED: {ex!r}")
        bar.set_postfix(measurable=n_meas, fail=n_fail)
