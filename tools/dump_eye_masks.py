"""以指定版本重新產生眼睛 mask（JSON 只存外接框，畫輪廓需要完整 mask）
用法：PIPELINE_VERSION=v3.1 python tools/dump_eye_masks.py outputs/masks_v3.1.json 117374 375493 398810
"""
import os, sys, json
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pipeline as P  # noqa: E402

out, ids = sys.argv[1], [int(x) for x in sys.argv[2:]] or [117374, 375493, 398810]
res = {}
for iid in ids:
    info = P.coco_split("val2017").imgs[iid]
    an = P.process(cv2.imread(P.find_image("val2017", info["file_name"])))
    res[iid] = [{s: (np.argwhere(a["eyes"][s]["mask"]).tolist() if "mask" in a["eyes"][s] else None) for s in ("left", "right")} for a in an]
json.dump(res, open(out, "w"))
print(P.VERSION, "->", out)
