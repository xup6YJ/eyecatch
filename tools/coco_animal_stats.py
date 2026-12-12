"""COCO 2017 (train+val) 動物類別分布統計 -> outputs/coco_animal_distribution.csv"""
import os, io, contextlib, collections
import pandas as pd
from pycocotools.coco import COCO

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ANIMALS = list(range(16, 26))
MIN_SIDE = 64   # 「夠大」: bbox 短邊 ≥ 64px, 眼睛才有機會有數個像素
rows = []
for split in ("train2017", "val2017"):
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(os.path.join(ROOT, f"data/coco/annotations/instances_{split}.json"))
    for cid in ANIMALS:
        anns = [a for a in c.loadAnns(c.getAnnIds(catIds=[cid], iscrowd=False))]
        per_img = collections.defaultdict(list)
        for a in anns:
            per_img[a["image_id"]].append(a)
        big = lambda a: min(a["bbox"][2:]) >= MIN_SIDE
        rows.append(dict(
            split=split, category=c.cats[cid]["name"],
            instances=len(anns), images=len(per_img),
            crowd_anns=len(c.getAnnIds(catIds=[cid], iscrowd=True)),
            small=sum(a["area"] < 32**2 for a in anns),
            medium=sum(32**2 <= a["area"] < 96**2 for a in anns),
            large=sum(a["area"] >= 96**2 for a in anns),
            inst_per_img=len(anns) / max(1, len(per_img)),
            imgs_ge2_same=sum(len(v) >= 2 for v in per_img.values()),
            imgs_ge2_same_big=sum(sum(map(big, v)) >= 2 for v in per_img.values()),
        ))
D = pd.DataFrame(rows)
D["large%"] = D.large / D.instances
D.to_csv(os.path.join(ROOT, "outputs/coco_animal_distribution.csv"), index=False)
with pd.option_context("display.width", 250, "display.float_format", "{:.2f}".format):
    for s in ("train2017", "val2017"):
        print(f"\n--- {s} ---")
        print(D[D.split == s].drop(columns="split").sort_values("instances", ascending=False).to_string(index=False))
