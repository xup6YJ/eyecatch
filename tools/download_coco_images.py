"""依 id 清單下載 COCO 圖片 (只下載需要的, 不下載整個資料集)
用法: SPECIES=cat python tools/download_coco_images.py
"""
import os, io, json, contextlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from pycocotools.coco import COCO

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "cat")
DST = {"val2017": "data/coco/val_ge2", "train2017": f"data/coco/train_{SPECIES}"}
for split, d in DST.items():
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(os.path.join(ROOT, f"data/coco/annotations/instances_{split}.json"))
    ids = json.load(open(os.path.join(ROOT, f"data/coco/{SPECIES}_{split}_ids.json")))
    os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    jobs = [(c.imgs[i]["coco_url"], os.path.join(ROOT, d, c.imgs[i]["file_name"])) for i in ids]
    jobs = [j for j in jobs if not os.path.exists(j[1])]

    def get(j):
        urllib.request.urlretrieve(*j)

    with ThreadPoolExecutor(16) as ex:
        list(tqdm(ex.map(get, jobs), total=len(jobs), desc=f"download {split}"))
