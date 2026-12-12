"""實驗 A: 以圖片為單位的配對 bootstrap, 估計兩設定 mask AP 差距的 95% CI
(對每個設定只 evaluate 一次; 每次重抽時重排 evalImgs 後再 accumulate, 可處理重複抽到的圖)"""
import os, io, json, copy, contextlib
import numpy as np
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# DATASET=oi_cat → 貓的外部開發集（Open Images V7，tools/build_openimages_cat.py）；預設為 COCO val
DATASET = os.environ.get("DATASET", "coco")
if DATASET == "oi_cat":
    GT_JSON = os.path.join(ROOT, "data/openimages/cat_dev/annotations.json")
    IDS_JSON = os.path.join(ROOT, "data/openimages/cat_dev/ids.json")
    IMG_DIR = os.path.join(ROOT, "data/openimages/cat_dev/images")
else:
    GT_JSON = os.path.join(ROOT, "data/coco/annotations/instances_val2017.json")
    IDS_JSON = os.path.join(ROOT, f"data/coco/{os.environ.get('SPECIES', 'sheep')}_val2017_ids.json")
    IMG_DIR = os.path.join(ROOT, "data/coco/val_ge2")
OUT = os.path.join(ROOT, "outputs", "exp_a" + ("" if os.environ.get("SPECIES", "sheep") == "sheep" else "_" + os.environ["SPECIES"]) + ("_oi" if DATASET == "oi_cat" else ""))
B, SEED = 2000, 0
SPECIES = os.environ.get("SPECIES", "sheep")
SHEEP = {"cat": 17, "dog": 18, "horse": 19, "sheep": 20, "cow": 21, "bear": 23}[SPECIES]
with contextlib.redirect_stdout(io.StringIO()):
    coco = COCO(GT_JSON)
ids = json.load(open(IDS_JSON))
CONF = ["m2f", "yolo", "yolo_sam2", "m2f_sam2"]
EV = {}
for c in CONF:
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(coco, coco.loadRes(os.path.join(OUT, f"results_{c}.json")), "segm")
        E.params.imgIds = ids; E.params.catIds = [SHEEP]; E.evaluate()
    EV[c] = E


def ap(E, sample):
    I, A = len(E.params.imgIds), len(E.params.areaRng)
    E2 = copy.copy(E)
    E2.evalImgs = [E.evalImgs[a * I + s] for a in range(A) for s in sample]
    p = copy.deepcopy(E.params); p.imgIds = list(range(len(sample)))
    E2.params = p; E2._paramsEval = copy.deepcopy(p)
    with contextlib.redirect_stdout(io.StringIO()):
        E2.accumulate()
    pr = E2.eval["precision"][:, :, 0, 0, -1]          # T x R, cat 0, area all, maxDet 100
    return float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0


rng = np.random.default_rng(SEED)
full = list(range(len(ids)))
base = {c: ap(EV[c], full) for c in CONF}
S = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
boot = {c: np.array([ap(EV[c], s) for s in tqdm(S, desc=f"bootstrap {c}", dynamic_ncols=True)]) for c in CONF}
print(f"\nmask AP (全部 {len(ids)} 張): " + ", ".join(f"{c}={base[c]:.3f}" for c in CONF))
for a, b in [("yolo", "m2f"), ("yolo_sam2", "yolo"), ("m2f_sam2", "m2f"), ("yolo_sam2", "m2f_sam2")]:
    d = boot[a] - boot[b]
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{a:10s} - {b:9s}: ΔAP={base[a]-base[b]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P(Δ>0)={np.mean(d > 0):.3f}")
