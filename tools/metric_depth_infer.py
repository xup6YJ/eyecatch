"""
單目度量深度推論（公制距離擴充用；不改動已凍結的 pixel pipeline）

對 outputs/v3_cat/json 裡每張貓圖跑一個度量深度模型，存：
  outputs/metric_depth/<model>/<image_id>.npz   depth (m, float16, 原圖解析度) + f_px (模型自估焦距)
  outputs/metric_depth/<model>/focal.csv         image_id, split, H, W, f_px, hfov_deg, ms

焦距一律由模型自行估計（COCO / Open Images 的 EXIF 已被移除，實測 0/400、0/500 張有 FocalLength），
Depth Pro 刻意傳 f_px=None，避免讀到任何 EXIF。

兩個模型的 numpy 需求互斥，各自一個 venv（見 docs/metric_distance.md）：
  $ENVS/env_depthpro/bin/python tools/metric_depth_infer.py --model depthpro
  $ENVS/env_unidepth/bin/python tools/metric_depth_infer.py --model unidepth
環境變數：WY_ROOT（資料所在的專案根目錄，預設為本檔上一層）、DEPTH_WEIGHTS（Depth Pro 權重路徑）
"""
import argparse, glob, json, math, os, time
import numpy as np, torch
from PIL import Image
from tqdm import tqdm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("WY_ROOT", HERE)
IMG_DIRS = ["data/coco/val_ge2", "data/coco/train_cat", "data/coco/train_sel", "data/coco/cand",
            "data/coco/train_person"]


def find_image(fname):
    for d in IMG_DIRS:
        p = os.path.join(ROOT, d, fname)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(fname)


def load_depthpro():
    import depth_pro
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    from dataclasses import replace
    cfg = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=os.environ["DEPTH_WEIGHTS"])
    model, transform = depth_pro.create_model_and_transforms(config=cfg, device=torch.device("cuda"),
                                                             precision=torch.half)
    model.eval()

    def run(img):  # img: PIL RGB
        x = transform(np.asarray(img))
        out = model.infer(x, f_px=None)  # None → 模型自估焦距
        return out["depth"].float().cpu().numpy(), float(out["focallength_px"])
    return run


def load_unidepth():
    from unidepth.models import UniDepthV2
    model = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14").cuda().eval()

    def run(img):
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).cuda()
        H, W = x.shape[1:]
        out = model.infer(x)  # 不給 intrinsics → 模型自估
        if tuple(out["depth"].shape[-2:]) != (H, W):
            # UniDepth 對特定尺寸（實測 333x500）會輸出錯誤形狀 → 右側補 1 px 再裁回。
            # 只補右側，不改變焦距與主點。
            run.n_padded += 1
            for p in range(1, 9):
                xp = torch.nn.functional.pad(x.float()[None], (0, p, 0, 0), mode="replicate")[0].byte()
                out = model.infer(xp)
                if tuple(out["depth"].shape[-2:]) == (H, W + p):
                    break
            out["depth"] = out["depth"][..., :H, :W]
        K = out["intrinsics"][0].cpu().numpy()
        return out["depth"][0, 0].float().cpu().numpy(), float((K[0, 0] + K[1, 1]) / 2)
    run.n_padded = 0
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["depthpro", "unidepth"], required=True)
    ap.add_argument("--json_dir", default=os.path.join(ROOT, "outputs/v3_cat/json"))
    ap.add_argument("--out", default=os.path.join(HERE, "outputs/metric_depth"))
    ap.add_argument("--list", default="", help="改用圖片清單 CSV（欄位 split,image_id,file），例如人類瞳距實驗")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out_dir = os.path.join(a.out, a.model)
    os.makedirs(out_dir, exist_ok=True)
    run = {"depthpro": load_depthpro, "unidepth": load_unidepth}[a.model]()

    if a.list:
        import csv
        files = [dict(split=r["split"], image_id=int(r["image_id"]), file=r["file"]) for r in csv.DictReader(open(a.list))]
    else:
        files = sorted(glob.glob(os.path.join(a.json_dir, "*.json")))
    if a.limit:
        files = files[:a.limit]
    rows = []
    with torch.inference_mode():
        for jf in tqdm(files, desc=a.model):
            meta = jf if isinstance(jf, dict) else json.load(open(jf))
            img = Image.open(find_image(meta["file"])).convert("RGB")
            W, H = img.size
            t = time.time()
            depth, f = run(img)
            ms = (time.time() - t) * 1000
            assert depth.shape == (H, W), (depth.shape, H, W)
            np.savez_compressed(os.path.join(out_dir, f"{meta['image_id']}.npz"),
                                depth=depth.astype(np.float16), f_px=f)
            rows.append((meta["image_id"], meta["split"], H, W, f,
                         math.degrees(2 * math.atan(W / 2 / f)), ms))
    with open(os.path.join(out_dir, "focal.csv"), "w") as fh:
        fh.write("image_id,split,H,W,f_px,hfov_deg,ms\n")
        for r in rows:
            fh.write(",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    print("done", len(rows), out_dir, "| padded workaround:", getattr(run, "n_padded", 0))


if __name__ == "__main__":
    main()
