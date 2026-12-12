"""產生 COCO 中「≥2 隻同物種 (iscrowd=0)」的 image id 清單
-> data/coco/<species>_{val2017,train2017}_ids.json
用法: SPECIES=cat python tools/make_ids.py
"""
import os, io, json, collections, contextlib
from pycocotools.coco import COCO

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "cat")
for split in ("val2017", "train2017"):
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(os.path.join(ROOT, f"data/coco/annotations/instances_{split}.json"))
    cid = c.getCatIds(catNms=[SPECIES])[0]
    cnt = collections.Counter(a["image_id"] for a in c.loadAnns(c.getAnnIds(catIds=[cid], iscrowd=False)))
    ids = sorted(i for i, n in cnt.items() if n >= 2)
    json.dump(ids, open(os.path.join(ROOT, f"data/coco/{SPECIES}_{split}_ids.json"), "w"))
    print(f"{split}: ≥2 隻 {SPECIES} {len(ids)} 張, {sum(cnt[i] for i in ids)} 隻")
