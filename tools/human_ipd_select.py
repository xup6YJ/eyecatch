"""
人類瞳距當尺：從 COCO person keypoint 人工標注挑出正面人臉（事前登記準則見 docs/metric_distance.md §7）

條件：鼻子、雙眼、雙耳皆 v=2（可見）；非 iscrowd；IPD_px ≥ 15。
  H1 同場景：本專案 512 張貓圖（outputs/v3_cat/json）中的人臉
  H2 一般場景：train2017 其他影像中，固定種子抽 N_IMG 張有合格人臉的影像
輸出：outputs/metric_depth/human_faces.csv、human_images.csv（給 metric_depth_infer.py --list）
"""
import glob, json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("WY_ROOT", HERE)
OUT = os.path.join(HERE, "outputs/metric_depth")
N_IMG, SEED, MIN_IPD = 600, 0, 15.0
os.makedirs(OUT, exist_ok=True)

cat_imgs = {}
for f in glob.glob(os.path.join(ROOT, "outputs/v3_cat/json/*.json")):
    d = json.load(open(f))
    cat_imgs[(d["split"], d["image_id"])] = d["file"]

rows = []
for split in ["train2017", "val2017"]:
    js = json.load(open(os.path.join(ROOT, f"data/coco/annotations/person_keypoints_{split}.json")))
    imgs = {i["id"]: i for i in js["images"]}
    for a in js["annotations"]:
        if a["iscrowd"] or a["num_keypoints"] < 5:
            continue
        k = np.array(a["keypoints"]).reshape(-1, 3)
        if not np.all(k[:5, 2] == 2):
            continue
        N, L, R = k[0, :2], k[1, :2], k[2, :2]
        ipd = float(np.linalg.norm(L - R))
        if ipd < MIN_IPD:
            continue
        frontal = ipd / ((np.linalg.norm(L - N) + np.linalg.norm(R - N)) / 2)
        im = imgs[a["image_id"]]
        rows.append(dict(split=split, image_id=a["image_id"], ann_id=a["id"], file=im["file_name"],
                         url=im["coco_url"], W=im["width"], H=im["height"],
                         Lx=L[0], Ly=L[1], Rx=R[0], Ry=R[1], Nx=N[0], Ny=N[1],
                         IPD_px=ipd, frontal_ratio=frontal,
                         in_cat_set=(split, a["image_id"]) in cat_imgs))
df = pd.DataFrame(rows)
print("合格人臉（全部）:", df.groupby("split").size().to_dict())

h1 = df[df.in_cat_set].assign(subset="H1")
cand = df[(df.split == "train2017") & ~df.in_cat_set]
ids = np.sort(cand.image_id.unique())
pick = set(np.random.default_rng(SEED).choice(ids, size=min(N_IMG, len(ids)), replace=False).tolist())
h2 = cand[cand.image_id.isin(pick)].assign(subset="H2")
faces = pd.concat([h1, h2])
faces.to_csv(os.path.join(OUT, "human_faces.csv"), index=False)
print("H1 同場景:", len(h1), "張臉 /", h1[["split", "image_id"]].drop_duplicates().shape[0], "張圖")
print("H2 一般:", len(h2), "張臉 /", h2.image_id.nunique(), "張圖")
imgs = faces[["split", "image_id", "file", "url"]].drop_duplicates()
imgs.to_csv(os.path.join(OUT, "human_images.csv"), index=False)
