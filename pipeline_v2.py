"""
COCO 多動物 → 動物輪廓分割 + 眼睛分割 → 雙眼距離 / 跨動物右眼距離 量測

Stage 1  動物實例分割 : Mask2Former (Swin-L, COCO instance)               -> 動物 mask + bbox
Stage 2  眼睛定位     : 兩個 pose 模型並列比較 (同一 ViTPose-H 架構, 同一前/後處理)
           coco  : HF usyd-community/vitpose-plus-huge, 只帶 COCO『人體』17-kp head (1=L_eye, 2=R_eye)
           ap10k : ViTPose++-H 的 AP-10K『動物』專家 + head (0=L_Eye, 1=R_Eye)  <- tools/convert_ap10k.py
           左右皆為「主體自身的解剖學左右」
Stage 3  眼睛分割     : SAM ViT-H, prompt = 眼睛 keypoint + 小 box  -> 眼睛 mask (影像 embedding 每張只算一次)
Stage 4  量測         : 眼睛中心兩種定義並報 — kp (heatmap 關鍵點) / centroid (眼睛 mask 質心)，歐氏距離 (px)
驗證                  : 動物 mask vs COCO GT (IoU, 另存 COCO results 供 COCOeval mask AP)
                        水平翻轉一致性 (鏡像後解剖學左右互換)

用法:
  python pipeline.py 555705 402473                       # 指定 image id (圖在 data/coco/val_ge2 或 cand)
  python pipeline.py --all                               # data/coco/ge2_ids.json 全部 (可中斷續跑)
  COCO_SPLIT=train2017 python pipeline.py --all          # data/coco/train2017_sel_ids.json (物種驗證抽樣)
  TARGET=sheep python pipeline.py --all                  # data/coco/sheep_val2017_ids.json (≥2 隻羊, 正式評估集)
"""
import json, sys, os, glob
import numpy as np, torch, cv2
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment
from transformers import (AutoImageProcessor, Mask2FormerForUniversalSegmentation,
                          VitPoseForPoseEstimation, SamModel, SamProcessor)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs")
TARGET = os.environ.get("TARGET", "all")                        # 例: TARGET=sheep 只偵測/量測羊
SPLIT = os.environ.get("COCO_SPLIT", "val2017")              # val2017 (預設) / train2017
SUB = ("" if SPLIT == "val2017" else f"{SPLIT}_") + ("" if TARGET == "all" else f"{TARGET}_")
OUT_JSON, OUT_VIS = os.path.join(OUT, SUB + "json"), os.path.join(OUT, SUB + "vis")
for d in (OUT_JSON, OUT_VIS): os.makedirs(d, exist_ok=True)
IMG_DIRS = [os.path.join(ROOT, d) for d in ("data/coco/val_ge2", "data/coco/cand", "data/coco/train_sel")]
DEV = "cuda"
ALL_ANIMALS = {"bird": 16, "cat": 17, "dog": 18, "horse": 19, "sheep": 20, "cow": 21,
               "elephant": 22, "bear": 23, "zebra": 24, "giraffe": 25}
ANIMAL_COCO_IDS = set(ALL_ANIMALS.values()) if TARGET == "all" else {ALL_ANIMALS[TARGET]}
SCORE_TH, KP_TH, MIN_AREA = 0.5, 0.3, 500
DEFS = ("kp", "centroid")                                     # 眼睛中心的兩種定義

POSE_CFG = {
    # HF 版 vitpose-plus 只有 COCO head; expert 0~4 輸出皆為 COCO 順序 (已實測), 用 0
    "coco":  dict(path="usyd-community/vitpose-plus-huge", L=1, R=2, N=0, dataset_index=0),
    "ap10k": dict(path=os.path.join(ROOT, "models/vitpose-h-ap10k-hf"), L=0, R=1, N=2, dataset_index=None),
}

coco = COCO(os.path.join(ROOT, f"data/coco/annotations/instances_{SPLIT}.json"))

# ---------------- models ----------------
m2f_proc = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-coco-instance")
m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
    "facebook/mask2former-swin-large-coco-instance").to(DEV).eval()
POSE = {k: (AutoImageProcessor.from_pretrained(c["path"]),
            VitPoseForPoseEstimation.from_pretrained(c["path"]).to(DEV).eval()) for k, c in POSE_CFG.items()}
sam_proc = SamProcessor.from_pretrained("facebook/sam-vit-huge")
sam = SamModel.from_pretrained("facebook/sam-vit-huge").to(DEV).eval()

m2f_label2name = m2f.config.id2label
name2cocoid = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}


def dist(p, q):
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


# ---------------- Stage 1: animal instance segmentation ----------------
@torch.no_grad()
def segment_animals(img):
    inp = m2f_proc(images=img, return_tensors="pt").to(DEV)
    out = m2f(**inp)
    r = m2f_proc.post_process_instance_segmentation(
        out, threshold=SCORE_TH, target_sizes=[img.size[::-1]], return_binary_maps=True)[0]
    animals = []
    for k, info in enumerate(r["segments_info"]):
        name = m2f_label2name[info["label_id"]]
        cid = name2cocoid.get(name)
        if cid not in ANIMAL_COCO_IDS:
            continue
        m = r["segmentation"][k].cpu().numpy().astype(bool)
        if m.sum() < MIN_AREA:
            continue
        ys, xs = np.where(m)
        animals.append(dict(category=name, category_id=cid, score=float(info["score"]), mask=m,
                            bbox=[int(xs.min()), int(ys.min()),
                                  int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                            pose={}))
    animals.sort(key=lambda a: a["bbox"][0])          # 由左至右編號
    return animals


# ---------------- Stage 2: eye keypoints (per pose model) ----------------
@torch.no_grad()
def eye_keypoints(img, animals, model):
    if not animals:
        return
    proc, net = POSE[model]; cfg = POSE_CFG[model]
    boxes = [[a["bbox"] for a in animals]]            # COCO xywh
    inp = proc(img, boxes=boxes, return_tensors="pt").to(DEV)
    kw = {} if cfg["dataset_index"] is None else \
        dict(dataset_index=torch.tensor([cfg["dataset_index"]] * len(animals), device=DEV))
    out = net(**inp, **kw)
    res = proc.post_process_pose_estimation(out, boxes=boxes)[0]
    for a, r in zip(animals, res):
        kp, sc = r["keypoints"].cpu().numpy(), r["scores"].cpu().numpy()
        eyes = {}
        for side in ("left", "right"):
            idx = cfg["L"] if side == "left" else cfg["R"]
            if sc[idx] >= KP_TH:
                eyes[side] = dict(kp=kp[idx].tolist(), kp_score=float(sc[idx]))
        # 鼻子: 用於判斷臉部朝向 (側臉時雙眼距離 << 眼-鼻距離, 雙眼距離無量測意義)
        a["pose"][model] = dict(eyes=eyes, nose=dict(kp=kp[cfg["N"]].tolist(), kp_score=float(sc[cfg["N"]])))


# ---------------- Stage 3: eye segmentation (SAM, batched prompts) ----------------
@torch.no_grad()
def sam_embed(img):
    inp = sam_proc(img, return_tensors="pt").to(DEV)
    return sam.get_image_embeddings(inp["pixel_values"])


@torch.no_grad()
def segment_eyes(img, emb, animals, model):
    W, H = img.size
    prompts = []                                       # (animal, eye dict, box, point)
    for a in animals:
        ek = a["pose"][model]["eyes"]
        if not ek:
            continue
        # 眼睛大小先驗: 兩眼距離的 ~0.3 為半邊長 (只看到一眼時用 bbox 尺寸估計)
        if len(ek) == 2:
            half = max(4.0, 0.30 * dist(ek["left"]["kp"], ek["right"]["kp"]))
        else:
            half = max(4.0, 0.04 * max(a["bbox"][2], a["bbox"][3]))
        for e in ek.values():
            x, y = e["kp"]
            box = [max(0, x - half), max(0, y - half), min(W - 1, x + half), min(H - 1, y + half)]
            prompts.append((a, e, box, [x, y]))
    if not prompts:
        return
    inp = sam_proc(img, input_boxes=[[p[2] for p in prompts]], input_points=[[[p[3]] for p in prompts]],
                   input_labels=[[[1] for _ in prompts]], return_tensors="pt").to(DEV)
    inp.pop("pixel_values")
    out = sam(image_embeddings=emb, **inp, multimask_output=True)
    masks = sam_proc.image_processor.post_process_masks(
        out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())[0]  # (N,3,H,W)
    ious = out.iou_scores[0].cpu().numpy()                                                         # (N,3)
    for n, (a, e, box, (x, y)) in enumerate(prompts):
        # 選 SAM 預測 IoU 最高、包含 keypoint、面積不超過 prompt box 1.2 倍的 mask (避免吃到整張臉)
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        xi, yi = min(W - 1, max(0, int(round(x)))), min(H - 1, max(0, int(round(y))))
        best, best_s = None, -1
        for j in range(masks.shape[1]):
            m = masks[n, j].numpy().astype(bool)
            area = m.sum()
            if area == 0 or area > 1.2 * box_area or not m[yi, xi]:
                continue
            if ious[n, j] > best_s:
                best, best_s = m, float(ious[n, j])
        if best is not None:
            ys, xs = np.where(best)
            e["mask"] = best
            e["sam_iou_pred"] = best_s
            e["mask_area"] = int(best.sum())
            e["centroid"] = [float(xs.mean()), float(ys.mean())]
            e["centroid_kp_offset_px"] = dist(e["centroid"], e["kp"])          # QC: 兩種定義的差距
            e["inside_animal_mask"] = bool(a["mask"][int(round(ys.mean())), int(round(xs.mean()))])
        # 無 mask -> 該眼沒有 centroid; centroid 版量測即無效 (不與 kp 混用)


# ---------------- Stage 4: measurement ----------------
def eye_pt(a, model, side, how):
    e = a["pose"][model]["eyes"].get(side)
    return None if e is None else e.get(how)


def measure(animals, model):
    """每個量都以兩種眼睛中心各算一次; 缺任一點即為 None (同一個量絕不混用兩種定義)。"""
    per = []
    for i, a in enumerate(animals):
        diag = float(np.hypot(a["bbox"][2], a["bbox"][3]))
        rec = dict(animal=i, category=a["category"])
        for how in DEFS:
            L, R = eye_pt(a, model, "left", how), eye_pt(a, model, "right", how)
            d = dist(L, R) if L and R else None
            rec[f"IOD_{how}_px"] = d
            rec[f"IOD_{how}_norm_bbox_diag"] = d / diag if d else None
        per.append(rec)
    pairs = []
    for i in range(len(animals)):
        for j in range(i + 1, len(animals)):
            pr = dict(a=i, b=j)
            for how in DEFS:
                p, q = eye_pt(animals[i], model, "right", how), eye_pt(animals[j], model, "right", how)
                d = dist(p, q) if p and q else None
                # 以兩隻動物平均雙眼距離做尺度正規化 (無相機內參時的相對量)
                ios = [per[k][f"IOD_{how}_px"] for k in (i, j) if per[k][f"IOD_{how}_px"]]
                pr[f"RR_{how}_px"] = d
                pr[f"RR_{how}_in_mean_IOD"] = d / float(np.mean(ios)) if d and ios else None
            pairs.append(pr)
    return per, pairs


# ---------------- validation ----------------
def gt_mask_iou(img_id, animals):
    """與 COCO GT 動物 mask 做匈牙利匹配 (IoU 最大化)，回傳每隻預測的 IoU"""
    anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
            if a["category_id"] in ANIMAL_COCO_IDS]
    gts = [coco.annToMask(a).astype(bool) for a in anns]
    if not gts or not animals:
        return []
    M = np.zeros((len(animals), len(gts)))
    for i, a in enumerate(animals):
        for j, g in enumerate(gts):
            M[i, j] = (a["mask"] & g).sum() / max(1, (a["mask"] | g).sum())
    ri, ci = linear_sum_assignment(-M)
    return [dict(animal=int(i), gt_ann_id=anns[j]["id"], mask_iou=float(M[i, j])) for i, j in zip(ri, ci)]


def match_flip(an0, an1):
    """以「翻轉回來的 mask」IoU 做匈牙利配對 (翻轉後由左至右的編號會變, 不能直接用編號)"""
    if not an0 or not an1:
        return {}, None
    M = np.array([[(a["mask"] & b["mask"][:, ::-1]).sum() / max(1, (a["mask"] | b["mask"][:, ::-1]).sum())
                   for b in an1] for a in an0])
    ri, ci = linear_sum_assignment(-M)
    return {int(i): int(j) for i, j in zip(ri, ci) if M[i, j] > 0.5}, M


def flip_check(an0, an1, match, M, W, model):
    """水平翻轉一致性。鏡像後解剖學左右互換:
    期望 IOD 不變; 翻轉圖的 L 眼 ≈ mirror(原 R 眼); 翻轉圖 R-R 距離 ≈ 原圖 L-L 距離。"""
    mir = lambda p: [W - 1 - p[0], p[1]]
    out = dict(per_animal=[], pairs=[])
    for i, j in match.items():
        r = dict(animal=i, flip_animal=j, mask_iou=float(M[i, j]))
        for how in DEFS:
            L0, R0 = eye_pt(an0[i], model, "left", how), eye_pt(an0[i], model, "right", how)
            L1, R1 = eye_pt(an1[j], model, "left", how), eye_pt(an1[j], model, "right", how)
            if L0 and R0 and L1 and R1:
                d0, d1 = dist(L0, R0), dist(L1, R1)
                r[how] = dict(IOD=d0, IOD_flip=d1, IOD_rel_diff=abs(d0 - d1) / d0 if d0 > 0 else None,
                              err_Lflip_vs_mirR=dist(L1, mir(R0)), err_Rflip_vs_mirL=dist(R1, mir(L0)))
        out["per_animal"].append(r)
    for i in range(len(an0)):
        for k in range(i + 1, len(an0)):
            if i not in match or k not in match:
                continue
            r = dict(a=i, b=k)
            for how in DEFS:
                p, q = eye_pt(an0[i], model, "left", how), eye_pt(an0[k], model, "left", how)
                pf, qf = eye_pt(an1[match[i]], model, "right", how), eye_pt(an1[match[k]], model, "right", how)
                if p and q and pf and qf:
                    LL, RRf = dist(p, q), dist(pf, qf)
                    r[how] = dict(LL_orig=LL, RR_flip=RRf, rel_diff=abs(LL - RRf) / LL if LL > 0 else None)
            out["pairs"].append(r)
    return out


# ---------------- visualization ----------------
F = lambda v: "--" if v is None else f"{v:.1f}"   # 標註格式: kp值/centroid值
COLORS = [(255, 80, 80), (80, 160, 255), (80, 220, 120), (255, 200, 0), (200, 120, 255), (0, 220, 220)]


def draw(img, animals, per, pairs, model, path):
    im = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    for i, a in enumerate(animals):
        c = np.array(COLORS[i % len(COLORS)][::-1])
        im[a["mask"]] = (0.6 * im[a["mask"]] + 0.4 * c).astype(np.uint8)
    for i, a in enumerate(animals):
        c = COLORS[i % len(COLORS)][::-1]
        cs, _ = cv2.findContours(a["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, c, 2)
        x, y, w, h = a["bbox"]
        cv2.rectangle(im, (x, y), (x + w, y + h), c, 1)
        cv2.putText(im, f"#{i} {a['category']} {a['score']:.2f}", (x + 3, y + 18), 0, 0.55, c, 2)
        eyes = a["pose"][model]["eyes"]
        for side, e in eyes.items():
            ec = (0, 255, 255) if side == "right" else (255, 0, 255)
            if "mask" in e:
                cs, _ = cv2.findContours(e["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cs, -1, ec, 1)
                ys, xs = np.where(e["mask"])
                cv2.rectangle(im, (int(xs.min()) - 2, int(ys.min()) - 2), (int(xs.max()) + 2, int(ys.max()) + 2), ec, 1)
                cv2.drawMarker(im, tuple(map(int, map(round, e["centroid"]))), (0, 255, 0),
                               cv2.MARKER_TILTED_CROSS, 6, 1)                  # x = mask 質心
            cx, cy = map(int, map(round, e["kp"]))
            cv2.drawMarker(im, (cx, cy), ec, cv2.MARKER_CROSS, 8, 1)          # + = keypoint
            cv2.putText(im, "R" if side == "right" else "L", (cx - 4, cy - 10), 0, 0.45, ec, 2)
        if "left" in eyes and "right" in eyes:
            p, q = [tuple(map(int, eyes[s]["kp"])) for s in ("left", "right")]
            cv2.line(im, p, q, (255, 255, 255), 1)
            mid = ((p[0] + q[0]) // 2 - 20, (p[1] + q[1]) // 2 + 22)
            cv2.putText(im, f"{F(per[i]['IOD_kp_px'])}/{F(per[i]['IOD_centroid_px'])}px", mid, 0, 0.5, (255, 255, 255), 2)
    for pr in pairs:
        if pr["RR_kp_px"] is None:
            continue
        p = tuple(map(int, animals[pr["a"]]["pose"][model]["eyes"]["right"]["kp"]))
        q = tuple(map(int, animals[pr["b"]]["pose"][model]["eyes"]["right"]["kp"]))
        cv2.line(im, p, q, (0, 255, 255), 1, cv2.LINE_AA)
        mid = ((p[0] + q[0]) // 2 - 30, (p[1] + q[1]) // 2 - 30)
        cv2.putText(im, f"R-R {F(pr['RR_kp_px'])}/{F(pr['RR_centroid_px'])}px", mid, 0, 0.5, (0, 255, 255), 2)
    cv2.putText(im, f"pose={model}  label: kp/centroid", (5, im.shape[0] - 8), 0, 0.5, (255, 255, 255), 2)
    cv2.imwrite(path, im)


# ---------------- driver ----------------
def process(img):
    animals = segment_animals(img)
    emb = sam_embed(img) if animals else None
    for model in POSE:
        eye_keypoints(img, animals, model)
        segment_eyes(img, emb, animals, model)
    return animals


def find_image(fn):
    for d in IMG_DIRS:
        p = os.path.join(d, fn)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(fn)


def serial_animal(a):
    return dict(category=a["category"], category_id=a["category_id"], score=a["score"], bbox=a["bbox"],
                mask_area=int(a["mask"].sum()),
                pose={m: {s: {k: v for k, v in e.items() if k != "mask"} for s, e in p["eyes"].items()}
                      | {"nose": p["nose"]} for m, p in a["pose"].items()})


def rle(mask):
    r = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    r["counts"] = r["counts"].decode()
    return r


def run(img_id, save_vis=True):
    info = coco.loadImgs(img_id)[0]
    img = Image.open(find_image(info["file_name"])).convert("RGB")
    W = img.size[0]
    an0 = process(img)
    an1 = process(img.transpose(Image.FLIP_LEFT_RIGHT))
    match, M = match_flip(an0, an1)
    rep = dict(image_id=img_id, file=info["file_name"], size=img.size,
               n_gt_animals=len([a for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
                                 if a["category_id"] in ANIMAL_COCO_IDS]),
               animals=[serial_animal(a) for a in an0],
               gt_mask_iou=gt_mask_iou(img_id, an0),
               coco_results=[dict(image_id=img_id, category_id=a["category_id"], score=a["score"],
                                  segmentation=rle(a["mask"])) for a in an0],
               models={})
    for model in POSE:
        per, pairs = measure(an0, model)
        rep["models"][model] = dict(per_animal=per, right_eye_pairs=pairs,
                                    flip_check=flip_check(an0, an1, match, M, W, model))
        if save_vis:
            draw(img, an0, per, pairs, model, os.path.join(OUT_VIS, f"{img_id}_{model}.jpg"))
    json.dump(rep, open(os.path.join(OUT_JSON, f"{img_id}.json"), "w"), indent=1)
    return rep


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--all":
        idf = (f"data/coco/{TARGET}_{SPLIT}_ids.json" if TARGET != "all" else
               "data/coco/ge2_ids.json" if SPLIT == "val2017" else f"data/coco/{SPLIT}_sel_ids.json")
        ids = json.load(open(os.path.join(ROOT, idf)))
        done = {int(os.path.basename(p)[:-5]) for p in glob.glob(os.path.join(OUT_JSON, "*.json"))}
        ids = [i for i in ids if i not in done]      # 續跑
    else:
        ids = [int(x) for x in args] or [555705]
    from tqdm import tqdm
    bar = tqdm(ids, desc=f"inference[{SPLIT}]", unit="img", dynamic_ncols=True)
    n_fail = 0
    for iid in bar:
        try:
            rep = run(iid)
        except Exception as ex:                       # 單張失敗不中斷整批
            n_fail += 1
            tqdm.write(f"{iid} FAILED: {ex!r}")
        else:
            k = rep["models"]["ap10k"]
            tqdm.write(f"{iid} animals={len(rep['animals'])}/{rep['n_gt_animals']}gt "
                       f"IOD(ap10k,kp)={[F(p['IOD_kp_px']) for p in k['per_animal']]}")
        bar.set_postfix(fail=n_fail)
