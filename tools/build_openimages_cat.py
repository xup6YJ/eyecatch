"""建立貓的外部開發集：Open Images V7（validation + test）→ COCO 格式 GT
篩選：該圖所有貓框都有 mask、且沒有 group 框；≥2 隻全部納入，其餘以亂數種子 0 抽到 N 張
輸出：data/openimages/cat_dev/{images/, annotations.json, ids.json, selection.csv}
用法：python tools/build_openimages_cat.py [N=500]
"""
import os, sys, io, json, zipfile, random, urllib.request
import numpy as np, pandas as pd
from PIL import Image
from pycocotools import mask as mu
from tqdm import tqdm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OI = os.path.join(ROOT, "data/openimages"); OUT = os.path.join(OI, "cat_dev")
ORIG, IMG = os.path.join(OUT, "images_orig"), os.path.join(OUT, "images")
LONG = 640                                   # 縮到與 COCO 相同的長邊 640 px（目標分布是 COCO；也避免原圖過大）
os.makedirs(ORIG, exist_ok=True); os.makedirs(IMG, exist_ok=True); os.makedirs(os.path.join(OI, "masks"), exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
CAT, COCO_CAT = "/m/01yrx", 17
BASE = "https://storage.googleapis.com/openimages/v5"

# ---- 篩選 ----
cand = []
for sp in ("validation", "test"):
    S = pd.read_csv(os.path.join(OI, f"{sp}-annotations-object-segmentation.csv")); S = S[S.LabelName == CAT]
    B = pd.read_csv(os.path.join(OI, f"{sp}-annotations-bbox.csv")); B = B[B.LabelName == CAT]
    nb, grp = B.groupby("ImageID").size(), B.groupby("ImageID").IsGroupOf.max()
    for iid, g in S.groupby("ImageID"):
        if grp.get(iid, 0) == 0 and nb.get(iid, 0) == len(g):
            cand.append(dict(split=sp, image_id=iid, n_cats=len(g), masks=g.MaskPath.tolist()))
multi = [c for c in cand if c["n_cats"] >= 2]; single = [c for c in cand if c["n_cats"] == 1]
random.Random(0).shuffle(single)
sel = multi + single[: max(0, N - len(multi))]
print(f"符合條件 {len(cand)} 張（≥2 隻 {len(multi)}）→ 選 {len(sel)} 張：≥2 隻 {len(multi)} + 單隻 {len(sel) - len(multi)}")
pd.DataFrame([{k: v for k, v in c.items() if k != "masks"} for c in sel]).to_csv(os.path.join(OUT, "selection.csv"), index=False)

# ---- 下載 mask zip（依 ImageID 第一個字元分 16 包），只解出需要的檔案 ----
need = {}
for c in sel:
    for m in c["masks"]:
        need.setdefault((c["split"], m[0]), set()).add(m)
for (sp, ch), files in tqdm(sorted(need.items()), desc="mask zips", unit="zip"):
    zp = os.path.join(OI, "masks", f"{sp}-masks-{ch}.zip")
    if not os.path.exists(zp):
        urllib.request.urlretrieve(f"{BASE}/{sp}-masks/{sp}-masks-{ch}.zip", zp)
    with zipfile.ZipFile(zp) as z:
        for f in files:
            dst = os.path.join(OI, "masks", f)
            if not os.path.exists(dst):
                open(dst, "wb").write(z.read(f))

# ---- 下載影像（Open Images 官方 S3 公開 bucket）----
for c in tqdm(sel, desc="images", unit="img"):
    dst = os.path.join(ORIG, c["image_id"] + ".jpg")
    if not os.path.exists(dst):
        urllib.request.urlretrieve(f"https://open-images-dataset.s3.amazonaws.com/{c['split']}/{c['image_id']}.jpg", dst)

# ---- 縮圖到長邊 640（與 COCO 相同）----
for c in tqdm(sel, desc="resize", unit="img"):
    dst = os.path.join(IMG, c["image_id"] + ".jpg")
    if not os.path.exists(dst):
        im = Image.open(os.path.join(ORIG, c["image_id"] + ".jpg")).convert("RGB"); s_ = LONG / max(im.size)
        if s_ < 1:
            im = im.resize((round(im.size[0] * s_), round(im.size[1] * s_)), Image.LANCZOS)
        im.save(dst, quality=92)

# ---- 轉成 COCO 格式（mask PNG 以最近鄰縮放到縮圖後的影像尺寸）----
images, anns, ids, aid = [], [], [], 1
for k, c in enumerate(tqdm(sel, desc="to COCO", unit="img"), start=1):
    W, H = Image.open(os.path.join(IMG, c["image_id"] + ".jpg")).size
    images.append(dict(id=k, file_name=c["image_id"] + ".jpg", width=W, height=H, oi_split=c["split"], oi_id=c["image_id"]))
    ids.append(k)
    for m in c["masks"]:
        mk = np.array(Image.open(os.path.join(OI, "masks", m)).convert("L").resize((W, H), Image.NEAREST)) > 0
        if not mk.any():
            continue
        r = mu.encode(np.asfortranarray(mk.astype(np.uint8))); area = float(mu.area(r)); bb = [float(v) for v in mu.toBbox(r)]
        r["counts"] = r["counts"].decode()
        anns.append(dict(id=aid, image_id=k, category_id=COCO_CAT, segmentation=r, area=area, bbox=bb, iscrowd=0)); aid += 1
json.dump(dict(images=images, annotations=anns, categories=[dict(id=COCO_CAT, name="cat")],
               info=dict(source="Open Images V7 (CC BY 4.0 annotations); images CC BY 2.0", note="dev set for EyeCatch")),
          open(os.path.join(OUT, "annotations.json"), "w"))
json.dump(ids, open(os.path.join(OUT, "ids.json"), "w"))
print(f"-> {OUT}: {len(images)} 張、{len(anns)} 隻貓")
