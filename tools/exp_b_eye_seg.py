"""實驗 B: 眼睛分割 (SAM ViT-H vs SAM 2.1-L) 與眼睛定位準確度 — Animal-Pose test 羊 (外部 GT, 已確認與 AP-10K 無重複)

Top-down: 以 GT bbox 輸入 pose 模型 (隔離偵測誤差)。
Pose: ap10k (主) / coco (對照)。眼睛 prompt = 預測 eye kp (正點) + 以 kp 為中心、半邊長 EYE_HALF·IOD_pred 的方框 (預設 0.30)。
眼睛分割設定 (同 prompt、同挑選規則: mask 需含 kp 且面積 ≤ 1.2·prompt 方框):
  samH_multi   SAM ViT-H (HF),  multimask 3 選 1 (預測 IoU 最高且合規)   <- 目前 pipeline
  samH_single  SAM ViT-H (HF),  單一 mask
  sam2_multi   SAM 2.1-L (ultralytics), multimask 3 選 1
  sam2_single  SAM 2.1-L, 單一 mask
指標 (以 GT 雙眼距離 IOD_gt 正規化):
  e = ||p - g|| / IOD_gt;  NME = mean(e);  PCK@t = mean(e ≤ t)
  IOD 相對誤差 = (IOD_pred - IOD_gt)/IOD_gt -> bias / MAPE / 中位|.|;  Bland-Altman (px)
  mask 成功率、mask 面積 / IOD_gt^2、分割耗時
另: 閘門 vs GT (正類 = GT 雙眼可見) 與幻覺率 (GT 不可見但 kp score ≥ 0.5)
用法: python tools/exp_b_eye_seg.py            (EYE_HALF=0.15 python ... 掃描 prompt 方框大小)
"""
import os, io, json, time, contextlib
import numpy as np, torch, cv2, pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, VitPoseForPoseEstimation, SamModel, SamProcessor
from ultralytics.models.sam.predict import SAM2Predictor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EYE_HALF = float(os.environ.get("EYE_HALF", "0.30"))      # 眼睛 prompt 方框半邊長 = EYE_HALF · IOD_pred
SPECIES = os.environ.get("SPECIES", "sheep")              # Animal-Pose test 類別: sheep / cat / dog / cow / horse
OUT = os.path.join(ROOT, "outputs", ("exp_b" if EYE_HALF == 0.30 else f"exp_b_half{EYE_HALF:.2f}")
                   + ("" if SPECIES == "sheep" else f"_{SPECIES}")); os.makedirs(OUT, exist_ok=True)
IMG_ROOT = os.path.join(ROOT, "data/animalpose/test_images/x")
DEV = "cuda"
POSE_CFG = {"ap10k": dict(path=os.path.join(ROOT, "models/vitpose-h-ap10k-hf"), L=0, R=1, N=2, di=None),
            "coco": dict(path="usyd-community/vitpose-plus-huge", L=1, R=2, N=0, di=0)}
SEGS = ["samH_multi", "samH_single", "sam2_multi", "sam2_single"]
G_SCORE, G_RES, G_FRONTAL, G_NOSE = 0.5, 15.0, 0.8, 0.5
d2 = lambda p, q: float(np.hypot(p[0] - q[0], p[1] - q[1]))

# ---------------- data ----------------
ann = json.load(open(os.path.join(ROOT, "data/animalpose/ann/annotations/animalpose_test.json")))
imgs = {i["id"]: i for i in ann["images"]}
items = []
for a in ann["annotations"]:
    fn = imgs[a["image_id"]]["file_name"]
    if f"/{SPECIES}/" not in fn:
        continue
    k = a["keypoints"]          # Animal-Pose 20 kp: 0=L_Eye, 1=R_Eye
    items.append(dict(file=fn, bbox=a["bbox"],
                      gtL=[k[0], k[1]] if k[2] > 0 else None, gtR=[k[3], k[4]] if k[5] > 0 else None))
print(f"Animal-Pose test {SPECIES} {len(items)} 隻; 雙眼皆標 {sum(bool(i['gtL'] and i['gtR']) for i in items)}")

# ---------------- models ----------------
POSE = {k: (AutoImageProcessor.from_pretrained(c["path"]),
            VitPoseForPoseEstimation.from_pretrained(c["path"]).to(DEV).eval()) for k, c in POSE_CFG.items()}
samH_proc = SamProcessor.from_pretrained("facebook/sam-vit-huge")
samH = SamModel.from_pretrained("facebook/sam-vit-huge").to(DEV).eval()
sam2 = SAM2Predictor(overrides=dict(model=os.path.join(ROOT, "models/sam2.1_l.pt"), imgsz=1024, save=False,
                                    verbose=False, conf=0.0))


@torch.no_grad()
def pose(img, bbox, model):
    proc, net = POSE[model]; c = POSE_CFG[model]
    inp = proc(img, boxes=[[bbox]], return_tensors="pt").to(DEV)
    kw = {} if c["di"] is None else dict(dataset_index=torch.tensor([c["di"]], device=DEV))
    r = proc.post_process_pose_estimation(net(**inp, **kw), boxes=[[bbox]])[0][0]
    kp, sc = r["keypoints"].cpu().numpy(), r["scores"].cpu().numpy()
    return {s: dict(kp=kp[c[s[0].upper()]].tolist(), score=float(sc[c[s[0].upper()]])) for s in ("left", "right")} | \
        {"nose": dict(kp=kp[c["N"]].tolist(), score=float(sc[c["N"]]))}


def prompts_for(ev, bbox, W, H):
    L, R = ev["left"]["kp"], ev["right"]["kp"]
    half = max(4.0, EYE_HALF * d2(L, R))
    out = []
    for s in ("left", "right"):
        x, y = ev[s]["kp"]
        out.append((s, [max(0, x - half), max(0, y - half), min(W - 1, x + half), min(H - 1, y + half)], [x, y]))
    return out


def select(cands, scores, box, xy, W, H, multi):
    """cands: (K,H,W) bool; 規則同 pipeline: 含 kp、面積 ≤ 1.2·box; multi 取合規者中預測分數最高"""
    area_box = (box[2] - box[0]) * (box[3] - box[1])
    xi, yi = min(W - 1, max(0, int(round(xy[0])))), min(H - 1, max(0, int(round(xy[1]))))
    best, bs = None, -1
    for m, s in zip(cands, scores):
        a = m.sum()
        if a == 0 or a > 1.2 * area_box or not m[yi, xi]:
            continue
        if s > bs:
            best, bs = m, s
    return best


@torch.no_grad()
def seg_samH(img, emb, prm, multi):
    W, H = img.size
    inp = samH_proc(img, input_boxes=[[p[1] for p in prm]], input_points=[[[p[2]] for p in prm]],
                    input_labels=[[[1] for _ in prm]], return_tensors="pt").to(DEV)
    inp.pop("pixel_values")
    o = samH(image_embeddings=emb, **inp, multimask_output=multi)
    ms = samH_proc.image_processor.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu(),
                                                      inp["reshaped_input_sizes"].cpu())[0].numpy().astype(bool)
    sc = o.iou_scores[0].cpu().numpy()
    return {s: select(ms[n], sc[n], box, xy, W, H, multi) for n, (s, box, xy) in enumerate(prm)}


@torch.no_grad()
def seg_sam2(path, W, H, prm, multi):
    m, b = sam2.inference_features(sam2.features, src_shape=(H, W), bboxes=[p[1] for p in prm],
                                   points=[[p[2]] for p in prm], labels=[[1] for _ in prm], multimask_output=multi)
    k = 3 if multi else 1
    ms = m.cpu().numpy().reshape(len(prm), k, H, W); sc = b[:, 4].cpu().numpy().reshape(len(prm), k)
    return {s: select(ms[n], sc[n], box, xy, W, H, multi) for n, (s, box, xy) in enumerate(prm)}


def sync():
    torch.cuda.synchronize()


rows, tm = [], {s: [] for s in SEGS}
vis = []
for n, it in enumerate(tqdm(items, desc="exp B", unit="sheep", dynamic_ncols=True)):
    path = os.path.join(IMG_ROOT, it["file"])
    img = Image.open(path).convert("RGB"); W, H = img.size
    with torch.no_grad():
        inp = samH_proc(img, return_tensors="pt").to(DEV)
        sync(); t = time.perf_counter(); embH = samH.get_image_embeddings(inp["pixel_values"]); sync(); tH = time.perf_counter() - t
    sync(); t = time.perf_counter(); sam2.set_image(path); sync(); t2 = time.perf_counter() - t
    gL, gR = it["gtL"], it["gtR"]
    both = bool(gL and gR); iod_gt = d2(gL, gR) if both else None
    for pm in POSE_CFG:
        ev = pose(img, it["bbox"], pm)
        iod_p = d2(ev["left"]["kp"], ev["right"]["kp"])
        fr = iod_p / max(1e-6, np.mean([d2(ev["left"]["kp"], ev["nose"]["kp"]), d2(ev["right"]["kp"], ev["nose"]["kp"])]))
        gate = (min(ev["left"]["score"], ev["right"]["score"]) >= G_SCORE and ev["nose"]["score"] >= G_NOSE
                and iod_p >= G_RES and fr >= G_FRONTAL)
        base = dict(idx=n, file=it["file"], pose=pm, gt_both=both, iod_gt=iod_gt, gate=gate, frontal=fr,
                    scL=ev["left"]["score"], scR=ev["right"]["score"], scN=ev["nose"]["score"],
                    hallu=sum(1 for s, g in (("left", gL), ("right", gR)) if g is None and ev[s]["score"] >= G_SCORE),
                    n_invisible=sum(g is None for g in (gL, gR)))
        prm = prompts_for(ev, it["bbox"], W, H)
        res = {}
        for sg in SEGS:
            sync(); t = time.perf_counter()
            res[sg] = seg_samH(img, embH, prm, sg.endswith("multi")) if sg.startswith("samH") else \
                seg_sam2(path, W, H, prm, sg.endswith("multi"))
            sync(); dt = time.perf_counter() - t
            if pm == "ap10k" and n > 0:
                tm[sg].append(1000 * (dt + (tH if sg.startswith("samH") else t2)))
        for how in ["kp"] + SEGS:
            r = dict(base, method=how)
            pts = {}
            for s in ("left", "right"):
                if how == "kp":
                    pts[s] = ev[s]["kp"]
                else:
                    m = res[how][s]
                    if m is not None:
                        ys, xs = np.where(m); pts[s] = [float(xs.mean()), float(ys.mean())]
                        r[f"area_{s}"] = int(m.sum())
            r["ok"] = len(pts) == 2
            if both and r["ok"]:
                pL, pR = pts["left"], pts["right"]
                r["eL"], r["eR"] = d2(pL, gL) / iod_gt, d2(pR, gR) / iod_gt
                r["eL_px"], r["eR_px"] = d2(pL, gL), d2(pR, gR)
                r["swap"] = d2(pL, gR) + d2(pR, gL) < d2(pL, gL) + d2(pR, gR)
                r["iod"] = d2(pL, pR); r["iod_rel"] = (r["iod"] - iod_gt) / iod_gt
            rows.append(r)
        if pm == "ap10k" and both and len(vis) < 8 and n % 9 == 0:
            vis.append((path, it, ev, res))

D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "exp_b_per_sheep.csv"), index=False)


def summarize(X):
    out = []
    for (pm, how), g in X.groupby(["pose", "method"], sort=False):
        b = g[g.gt_both]
        v = b[b.eL.notna()] if "eL" in b else b.iloc[:0]
        e = pd.concat([v.eL, v.eR]); diff = v.iod - v.iod_gt
        out.append({"pose": pm, "method": how, "n(GT雙眼)": len(b), "mask成功率": b.ok.mean(),
                    "NME": e.mean(), "PCK@0.05": (e <= .05).mean(), "PCK@0.1": (e <= .1).mean(), "PCK@0.2": (e <= .2).mean(),
                    "眼誤差中位px": pd.concat([v.eL_px, v.eR_px]).median(), "左右錯置": v.swap.mean(),
                    "IOD bias": v.iod_rel.mean(), "IOD MAPE": v.iod_rel.abs().mean(), "IOD |err|中位": v.iod_rel.abs().median(),
                    "BA mean px": diff.mean(), "BA ±1.96SD px": 1.96 * diff.std(),
                    "mask面積/IOD²中位": (pd.concat([v.get("area_left", pd.Series(dtype=float)), v.get("area_right", pd.Series(dtype=float))])
                                       / pd.concat([v.iod_gt, v.iod_gt]) ** 2).median() if how != "kp" else np.nan})
    return pd.DataFrame(out)


fmt = {"display.float_format": "{:.3f}".format, "display.width": 300, "display.max_columns": 30}
S_all = summarize(D); S_all.to_csv(os.path.join(OUT, "exp_b_summary_all.csv"), index=False)
S_gate = summarize(D[D.gate]); S_gate.to_csv(os.path.join(OUT, "exp_b_summary_gated.csv"), index=False)
with pd.option_context(*sum(fmt.items(), ())):
    print("\n=== 實驗 B：全部 GT 雙眼可見的羊 ===\n" + S_all.to_string(index=False))
    print("\n=== 實驗 B：其中通過閘門者 ===\n" + S_gate.to_string(index=False))
print("\n=== 眼睛分割耗時 (ms/img, 含該 SAM 的 image embedding + 2 眼 prompt; ap10k) ===")
print({k: round(float(np.mean(v)), 1) for k, v in tm.items()})

print("\n=== 閘門 vs GT (Animal-Pose; 正類 = GT 雙眼可見) ===")
K = D[D.method == "kp"]
for pm, g in K.groupby("pose"):
    tp = (g.gate & g.gt_both).sum(); fp = (g.gate & ~g.gt_both).sum(); fn = (~g.gate & g.gt_both).sum()
    acc_in = g[g.gate & g.gt_both].iod_rel.abs().median(); acc_out = g[~g.gate & g.gt_both].iod_rel.abs().median()
    inv = g.n_invisible.sum()
    print(f"{pm:6s} precision={tp/max(1,tp+fp):.1%} recall={tp/max(1,tp+fn):.1%} (TP={tp} FP={fp} FN={fn}) | "
          f"IOD|err|中位 通過={acc_in:.1%} 未通過={acc_out:.1%} | 幻覺: GT 不可見的 {inv} 眼中有 {g.hallu.sum()} 眼 score≥{G_SCORE} ({g.hallu.sum()/max(1,inv):.1%})")

# 視覺化
tiles = []
for path, it, ev, res in vis:
    im = cv2.imread(path)
    c = np.mean([ev["left"]["kp"], ev["right"]["kp"]], 0); h = max(30, 1.0 * d2(ev["left"]["kp"], ev["right"]["kp"]))
    x0, y0 = int(max(0, c[0] - h)), int(max(0, c[1] - h * 0.7))
    row = []
    for sg in ["samH_multi", "sam2_multi"]:
        t = im.copy()
        for s, col in (("left", (255, 0, 255)), ("right", (0, 255, 255))):
            m = res[sg][s]
            if m is not None:
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(t, cs, -1, col, 1)
            g = it["gtL"] if s == "left" else it["gtR"]
            cv2.drawMarker(t, tuple(map(int, g)), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
            cv2.circle(t, tuple(map(int, ev[s]["kp"])), 3, (255, 128, 0), -1)
        crop = t[y0:int(c[1] + h * 0.7), x0:int(c[0] + h)]
        crop = cv2.resize(crop, (360, int(360 * crop.shape[0] / max(1, crop.shape[1]))))
        cv2.putText(crop, sg, (4, 18), 0, 0.55, (255, 255, 255), 2)
        row.append(crop)
    hh = max(r.shape[0] for r in row)
    tiles.append(np.hstack([cv2.copyMakeBorder(r, 0, hh - r.shape[0], 0, 4, cv2.BORDER_CONSTANT) for r in row]))
if tiles:
    ww = max(t.shape[1] for t in tiles)
    cv2.imwrite(os.path.join(OUT, "vis_eyes.jpg"), np.vstack([cv2.copyMakeBorder(t, 0, 4, 0, ww - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]))
print("->", OUT)
