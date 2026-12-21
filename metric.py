"""
公制距離（mm）估計 —— 疊加在 pipeline.py 的 pixel 量測之上；不修改凍結的 pipeline.py（v3.1，sha256 d58983eb1bc1）

方法（選擇與驗證見 README §7.3）：
  Depth Pro（Apple）由單張影像同時估「度量深度 Z（公尺）」與「焦距 f（px）」；COCO 圖沒有 EXIF，一律由模型自估。
  頭部深度 Z_head = 以雙眼中點為圓心、半徑 0.5·IOD_px 的圓 ∩ 該隻自己的輪廓 mask，取深度中位數（雙眼共用）
  IOD_mm = IOD_px · Z_head / f · 1000
  R–R_mm = ‖P_a − P_b‖，P = ((u−cx)·Z_head/f, (v−cy)·Z_head/f, Z_head)，cx, cy = 影像中心
不確定度：以 COCO 人臉瞳距當尺，Depth Pro 尺度偏差 ×0.97、單張 ±12%；加上 pixel IOD 誤差約 6% → 貓 IOD_mm 約 ±13%。
          不做校正（使用者決定）。R–R_mm 還含兩隻的相對深度誤差，未直接驗證。

環境變數：METRIC=1/0（預設 1）、DEPTH_PRO_WEIGHTS（預設 models/depth_pro.pt）
"""
import os
import numpy as np, torch

ROOT = os.path.dirname(os.path.abspath(__file__))
ENABLED = os.environ.get("METRIC", "1") == "1"
WEIGHTS = os.environ.get("DEPTH_PRO_WEIGHTS", os.path.join(ROOT, "models/depth_pro.pt"))
Z_RADIUS = 0.5                     # 頭部深度取樣半徑 / IOD_px（r = 0.3 / 0.5 / 1.0 結果差 ≤ 1%）
IOD_UNCERTAINTY = 0.13             # 貓 IOD_mm 的單張相對不確定度（見上）
SCALE_UNCERTAINTY = 0.12           # 深度 × 焦距的單張尺度不確定度（人臉瞳距實測）
DEFS = ("kp", "centroid")
MODEL_NAME = "Depth Pro (apple/DepthPro, commit 9e65e4d)"

_model = _transform = None


def load():
    """載入 Depth Pro（約 1.9 GB，fp16）。METRIC=0 時不載入。"""
    global _model, _transform
    if not ENABLED or _model is not None:
        return
    if not os.path.exists(WEIGHTS):
        raise SystemExit(f"\n錯誤：找不到 Depth Pro 權重 {WEIGHTS}\n"
                         "請執行 bash scripts/download_models.sh，或設定 METRIC=0 只輸出像素距離。\n")
    import depth_pro
    from dataclasses import replace
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    cfg = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=WEIGHTS)
    _model, _transform = depth_pro.create_model_and_transforms(config=cfg, device=torch.device("cuda"),
                                                               precision=torch.half)
    _model.eval()


@torch.inference_mode()
def depth_and_focal(bgr):
    """回傳 (depth [H,W] 公尺, f_px)。焦距由模型自估（f_px=None，不讀 EXIF）。"""
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    out = _model.infer(_transform(rgb), f_px=None)
    # 與驗證實驗相同：深度以 float16 保存後再使用（tools/metric_depth_infer.py）
    depth = out["depth"].float().cpu().numpy().astype(np.float16).astype(np.float32)
    return depth, float(out["focallength_px"])


def _disk_median(depth, cx, cy, r, mask=None):
    H, W = depth.shape
    yy, xx = np.ogrid[:H, :W]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= max(r, 1.5) ** 2
    if mask is not None and (m & mask).sum() >= 3:
        m = m & mask
    v = depth[m].astype(np.float64)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.median(v)) if len(v) else None


def add_mm(bgr, animals, per, pairs):
    """在 pipeline.measure() 的輸出上加入 mm 欄位（就地修改 per / pairs），並回傳影像層級資訊。

    新增欄位（kp / centroid 兩種眼睛中心各一份，缺點或缺深度即為 None）：
      per[i]:  IOD_{how}_mm、Z_head_{how}_m（頭部深度，公尺）
      pairs:   RR_{how}_mm
    不看閘門：未通過閘門者也照算，是否採用由呼叫端依 measurable / both_measurable 決定（同 measure()）。
    METRIC=0 時不做任何事，回傳 None。
    """
    if not ENABLED:
        return None
    load()
    depth, f = depth_and_focal(bgr)                  # 整張圖一次推論：公制深度圖（公尺）+ 模型自估焦距（px）
    H, W = depth.shape
    c = np.array([W / 2, H / 2])                     # 主點假設在影像中心
    heads = {}                                       # (動物編號, 定義) → Z_head，供下面 R–R 反投影共用

    # ① 每隻：雙眼共用一個頭部深度（各眼各取 Z 會讓 IOD 高估約 12%，README §7.3）
    for i, a in enumerate(animals):
        for how in DEFS:
            L, R = a["eyes"]["left"].get(how), a["eyes"]["right"].get(how)
            Z = iod_mm = None
            if L and R:
                L, R = np.asarray(L, float), np.asarray(R, float)
                iod = float(np.linalg.norm(L - R))
                # 頭部深度 = 雙眼中點為圓心、半徑 Z_RADIUS·IOD 的圓 ∩ 自身輪廓 的深度中位數（避開背景與前方另一隻）
                Z = _disk_median(depth, *((L + R) / 2), Z_RADIUS * iod, a["mask"])
                # 針孔模型：實際長度 = 像素長度 · Z / f；假設 IOD 與影像平面平行（側臉由閘門正面度擋掉）
                iod_mm = iod * Z / f * 1000 if Z else None
            per[i][f"IOD_{how}_mm"] = iod_mm
            per[i][f"Z_head_{how}_m"] = Z
            heads[(i, how)] = Z

    # ② 每對：右眼反投影成相機座標 3D 點 P = ((u−cx)·Z/f, (v−cy)·Z/f, Z)，取歐氏距離
    #    與 IOD 不同，兩隻前後的深度差也算進去；深度用各自的 Z_head（不是右眼單點深度）
    for pr in pairs:
        for how in DEFS:
            pts = []
            for k in (pr["a"], pr["b"]):
                e, Z = animals[k]["eyes"]["right"].get(how), heads[(k, how)]
                pts.append(None if (e is None or Z is None) else
                           np.r_[(np.asarray(e, float) - c) * Z / f, Z])
            pr[f"RR_{how}_mm"] = float(np.linalg.norm(pts[0] - pts[1]) * 1000) if all(p is not None for p in pts) else None

    # ③ 影像層級資訊：焦距、水平視角（檢查焦距估計是否合理用）與不確定度常數
    return dict(model=MODEL_NAME, focal_px=f, hfov_deg=float(np.degrees(2 * np.arctan(W / 2 / f))),
                iod_mm_uncertainty=IOD_UNCERTAINTY, scale_uncertainty=SCALE_UNCERTAINTY)


def annotate(path, animals, per, pairs):
    """在 pipeline.draw() 產生的圖上加註 mm（質心定義）。"""
    if not ENABLED:
        return
    import cv2
    im = cv2.imread(path)
    for i, a in enumerate(animals):
        v = per[i].get("IOD_centroid_mm")
        if a["measurable"] and v:
            p, q = (np.asarray(a["eyes"][s]["kp"]) for s in ("left", "right"))
            x, y = ((p + q) / 2).astype(int)
            cv2.putText(im, f"~{v:.0f} mm", (int(x) - 50, int(y) + 38), 0, 0.5, (255, 255, 255), 2)
    for pr in pairs:
        v = pr.get("RR_centroid_mm")
        if pr["both_measurable"] and v:
            p = np.asarray(animals[pr["a"]]["eyes"]["right"]["kp"]); q = np.asarray(animals[pr["b"]]["eyes"]["right"]["kp"])
            x, y = ((p + q) / 2).astype(int)
            cv2.putText(im, f"~{v / 10:.0f} cm", (int(x) - 50, int(y) - 30), 0, 0.5, (0, 255, 255), 2)
    cv2.putText(im, f"mm/cm: Depth Pro estimate, IOD +-{IOD_UNCERTAINTY:.0%} (centroid)", (5, im.shape[0] - 26), 0, 0.45,
                (255, 255, 255), 1)
    cv2.imwrite(path, im)
