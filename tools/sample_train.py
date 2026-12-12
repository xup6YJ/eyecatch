"""從 train2017 為候選物種抽樣: 同物種 ≥2 隻且 bbox 短邊 ≥64px 的圖, 每物種 N 張 (seed 固定)"""
import os, io, json, random, contextlib, collections
from pycocotools.coco import COCO
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES, N, SEED = ["sheep", "cow", "bear", "horse"], 100, 0
with contextlib.redirect_stdout(io.StringIO()):
    c = COCO(os.path.join(ROOT, "data/coco/annotations/instances_train2017.json"))
name2id = {v["name"]: k for k, v in c.cats.items()}
sel, urls = {}, []
for sp in SPECIES:
    cnt = collections.Counter(a["image_id"] for a in c.loadAnns(c.getAnnIds(catIds=[name2id[sp]], iscrowd=False))
                              if min(a["bbox"][2:]) >= 64)
    pool = sorted(i for i, n in cnt.items() if n >= 2)
    random.Random(SEED).shuffle(pool)
    sel[sp] = pool[:N]
    urls += [c.imgs[i]["coco_url"] for i in sel[sp]]
    print(sp, "pool", len(pool), "->", len(sel[sp]))
ids = sorted({i for v in sel.values() for i in v})
json.dump(ids, open(os.path.join(ROOT, "data/coco/train2017_sel_ids.json"), "w"))
json.dump(sel, open(os.path.join(ROOT, "data/coco/train2017_sel_by_species.json"), "w"))
open(os.path.join(ROOT, "data/coco/train2017_sel_urls.txt"), "w").write("\n".join(urls))
