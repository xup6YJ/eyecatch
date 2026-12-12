"""
公制距離擴充的評估：依 docs/metric_distance.md 事前登記的 T1 / T2 / T3 準則。

輸入：outputs/<PIPELINE_VERSION>_cat/{per_animal,pairs}.csv、json（貓 mask；預設 v3.1）
      outputs/metric_depth/<model>/<image_id>.npz（tools/metric_depth_infer.py 的輸出）
輸出：outputs/metric_depth/per_cat_mm.csv、pairs_mm.csv、report.txt

用法：./env/bin/python tools/metric_distance_eval.py
"""
import json, os
import numpy as np, pandas as pd
from pycocotools import mask as mask_utils

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("WY_ROOT", HERE)
# PIPELINE_VERSION：使用哪一版 pipeline 的量測結果（最終版本 v3.1；README §7.2.7）
VER = os.environ.get("PIPELINE_VERSION", "v3.1")
V3 = os.path.join(ROOT, f"outputs/{VER}_cat")
# METRIC_DEPTH_DIR：深度推論結果（tools/metric_depth_infer.py 的輸出，不隨版本改變）
MD = os.environ.get("METRIC_DEPTH_DIR", os.path.join(HERE, "outputs/metric_depth"))
# METRIC_OUT_DIR：本腳本的輸出（per_cat_mm.csv、pairs_mm.csv、report.txt）；預設與深度結果同資料夾
OUT_DIR = os.environ.get("METRIC_OUT_DIR", MD)
MODELS = ["depthpro", "unidepth"]
RADII = [0.3, 0.5, 1.0]
R_MAIN = 0.5
DEFS = {"centroid": ("left_cen_x", "left_cen_y", "right_cen_x", "right_cen_y"),
        "kp": ("left_kp_x", "left_kp_y", "right_kp_x", "right_kp_y")}
rng = np.random.default_rng(0)


def jname(split, iid):
    p = os.path.join(V3, "json", f"{split}_{iid}.json")
    return p if os.path.exists(p) else os.path.join(V3, "json", f"{iid}.json")


def disk_median(depth, cx, cy, r, mask=None):
    H, W = depth.shape
    yy, xx = np.ogrid[:H, :W]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= max(r, 1.5) ** 2
    if mask is not None and (m & mask).sum() >= 3:
        m = m & mask
    v = depth[m].astype(np.float64)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.median(v)) if len(v) else np.nan


def per_cat():
    pa = pd.read_csv(os.path.join(V3, "per_animal.csv"))
    pa = pa[pa.measurable & ~pa.excluded].copy()
    rows, cache = [], {}
    for _, r in pa.iterrows():
        key = (r.split, r.image_id)
        if key not in cache:
            meta = json.load(open(jname(*key)))
            cache.clear()
            cache[key] = dict(meta=meta, depth={m: np.load(os.path.join(MD, m, f"{r.image_id}.npz"))
                                                 for m in MODELS})
        meta, dz = cache[key]["meta"], cache[key]["depth"]
        seg = meta["coco_results"][int(r.animal)]["segmentation"]
        own = mask_utils.decode(seg).astype(bool)
        for dname, (lx, ly, rx, ry) in DEFS.items():
            L = np.array([r[lx], r[ly]]); R = np.array([r[rx], r[ry]])
            if not np.all(np.isfinite(np.r_[L, R])):
                continue
            iod = float(np.linalg.norm(L - R)); mid = (L + R) / 2
            for m in MODELS:
                depth = dz[m]["depth"].astype(np.float32); f = float(dz[m]["f_px"])
                H, W = depth.shape; c = np.array([W / 2, H / 2])
                row = dict(split=r.split, image_id=r.image_id, animal=int(r.animal), eye_def=dname, model=m,
                           IOD_px=iod, f_px=f, H=H, W=W, Rx=R[0], Ry=R[1])
                for rad in RADII:
                    Z = disk_median(depth, *mid, rad * iod, own)
                    row[f"Z_r{rad}"] = Z
                    row[f"IOD_mm_r{rad}"] = iod * Z / f * 1000
                # 陷阱示範：左右眼各自取 Z 再 3D 反投影
                ZL = disk_median(depth, *L, 0.15 * iod, own); ZR = disk_median(depth, *R, 0.15 * iod, own)
                PL = np.r_[(L - c) * ZL / f, ZL]; PR = np.r_[(R - c) * ZR / f, ZR]
                row["IOD_mm_pereye3d"] = float(np.linalg.norm(PL - PR) * 1000)
                row["dZ_eyes_mm"] = (ZL - ZR) * 1000
                rows.append(row)
    return pd.DataFrame(rows)


def boot_slope(x, y, n=2000):
    sl = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0:
            sl.append(np.polyfit(x[i], y[i], 1)[0])
    return np.polyfit(x, y, 1)[0], np.percentile(sl, [2.5, 97.5])


def robust_sd(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def main():
    pc = per_cat()
    pc.to_csv(os.path.join(OUT_DIR, "per_cat_mm.csv"), index=False)
    pr = pd.read_csv(os.path.join(V3, "pairs.csv"))
    pr = pr[pr.both_measurable & ~pr.excluded]
    out = []
    P = lambda s="": out.append(s)
    P("公制距離擴充評估（準則見 docs/metric_distance.md）")
    P(f"可量測貓：{pc[pc.eye_def=='centroid'].groupby('split').size().div(len(MODELS)).to_dict()}")

    # ---- 焦距 ----
    P("\n## 焦距估計（兩模型、全部 512 張）")
    fc = {m: pd.read_csv(os.path.join(MD, m, "focal.csv")).set_index(["split", "image_id"]) for m in MODELS}
    for m in MODELS:
        h = fc[m].hfov_deg
        P(f"{m:9s} 水平視角 中位 {h.median():.1f}°  5–95% [{h.quantile(.05):.1f}, {h.quantile(.95):.1f}]°")
    lf = np.log(fc["depthpro"].f_px / fc["unidepth"].f_px)
    P(f"log(f_dp/f_ud)：中位 {lf.median():+.3f}（×{np.exp(lf.median()):.2f}），穩健 SD {robust_sd(lf):.3f}；"
      f"相差 >25% 的影像 {np.mean(np.abs(lf) > np.log(1.25)) * 100:.1f}%")

    pairrows = []
    for dname in DEFS:
        for split in ["train2017", "val2017"]:
            sub = pc[(pc.eye_def == dname) & (pc.split == split)]
            tag = f"[{dname} | {split}{'（凍結測試集，只描述）' if split == 'val2017' else ''}]"
            # ---- T1 ----
            P(f"\n## T1 相對深度 {tag}")
            for m in MODELS:
                for rad in RADII:
                    s = sub[sub.model == m].set_index(["image_id", "animal"])
                    xs, ys, mm_r, px_r = [], [], [], []
                    for _, q in pr[pr.split == split].iterrows():
                        a, b = (q.image_id, q.a), (q.image_id, q.b)
                        if a not in s.index or b not in s.index:
                            continue
                        A, B = s.loc[a], s.loc[b]
                        lx = np.log(A[f"Z_r{rad}"] / B[f"Z_r{rad}"]); ly = np.log(A.IOD_px / B.IOD_px)
                        if np.isfinite(lx) and np.isfinite(ly):
                            xs.append(lx); ys.append(ly)
                            mm_r.append(np.log(A[f"IOD_mm_r{rad}"] / B[f"IOD_mm_r{rad}"])); px_r.append(ly)
                        if rad == R_MAIN:
                            Pa = np.r_[(np.array([A.Rx, A.Ry]) - [A.W / 2, A.H / 2]) * A[f"Z_r{rad}"] / A.f_px, A[f"Z_r{rad}"]]
                            Pb = np.r_[(np.array([B.Rx, B.Ry]) - [B.W / 2, B.H / 2]) * B[f"Z_r{rad}"] / B.f_px, B[f"Z_r{rad}"]]
                            pairrows.append(dict(split=split, eye_def=dname, model=m, image_id=q.image_id, a=q.a, b=q.b,
                                                 RR_px=float(np.hypot(A.Rx - B.Rx, A.Ry - B.Ry)),
                                                 RR_mm_3d=float(np.linalg.norm(Pa - Pb) * 1000),
                                                 dZ_m=float(A[f"Z_r{rad}"] - B[f"Z_r{rad}"])))
                    xs, ys, mm_r, px_r = map(np.array, (xs, ys, mm_r, px_r))
                    if len(xs) < 3:
                        P(f"{m:9s} r={rad}: n={len(xs)}（太少）"); continue
                    sl, ci = boot_slope(xs, ys) if split == "train2017" else (np.polyfit(xs, ys, 1)[0], [np.nan] * 2)
                    P(f"{m:9s} r={rad}: n={len(xs)}  斜率 {sl:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  "
                      f"median|log比| px {np.median(np.abs(px_r)):.3f} → mm {np.median(np.abs(mm_r)):.3f}  "
                      f"mm 較接近 1：{np.mean(np.abs(mm_r) < np.abs(px_r)) * 100:.0f}%  "
                      f"|log Z比| 中位 {np.median(np.abs(xs)):.3f}")
            # ---- T2 / T3 ----
            P(f"\n## T2 / T3 絕對尺度 {tag}（r={R_MAIN}）")
            P(f"log(IOD_px) 穩健 SD {robust_sd(np.log(sub[sub.model == MODELS[0]].IOD_px)):.3f}")
            for m in MODELS:
                v = sub[sub.model == m][f"IOD_mm_r{R_MAIN}"]
                P(f"{m:9s} IOD_mm 中位 {v.median():.1f}  5–95% [{v.quantile(.05):.1f}, {v.quantile(.95):.1f}]  "
                  f"log 穩健 SD {robust_sd(np.log(v)):.3f}")
                pe = sub[sub.model == m]
                P(f"{'':9s} 陷阱示範（各眼各自取 Z）：IOD_mm 中位 {pe.IOD_mm_pereye3d.median():.1f}  "
                  f"log 穩健 SD {robust_sd(np.log(pe.IOD_mm_pereye3d)):.3f}；|ΔZ 雙眼| 中位 {pe.dZ_eyes_mm.abs().median():.1f} mm")
            w = sub.pivot_table(index=["image_id", "animal"], columns="model",
                                values=[f"IOD_mm_r{R_MAIN}", "f_px", f"Z_r{R_MAIN}"])
            d = np.log(w[(f"IOD_mm_r{R_MAIN}", "depthpro")] / w[(f"IOD_mm_r{R_MAIN}", "unidepth")])
            dz = np.log(w[(f"Z_r{R_MAIN}", "depthpro")] / w[(f"Z_r{R_MAIN}", "unidepth")])
            df = np.log(w[("f_px", "depthpro")] / w[("f_px", "unidepth")])
            P(f"兩模型 log(IOD_mm) BA：平均 {d.mean():+.3f}（×{np.exp(d.mean()):.2f}），LoA ±{1.96 * d.std():.3f}；"
              f"拆解 log Z 差 {dz.mean():+.3f}±{dz.std():.3f}、log f 差 {df.mean():+.3f}±{df.std():.3f}、"
              f"corr(logZ差, logf差) {np.corrcoef(dz, df)[0, 1]:+.2f}")

    prd = pd.DataFrame(pairrows)
    prd.to_csv(os.path.join(OUT_DIR, "pairs_mm.csv"), index=False)
    P("\n## R–R（centroid, r=0.5）")
    for split in ["train2017", "val2017"]:
        s = prd[(prd.eye_def == "centroid") & (prd.split == split)]
        for m in MODELS:
            q = s[s.model == m]
            P(f"{split} {m:9s} n={len(q)}  R–R_mm 中位 {q.RR_mm_3d.median():.0f}  "
              f"|ΔZ| 中位 {q.dZ_m.abs().median() * 100:.1f} cm")
        w = s.pivot_table(index=["image_id", "a", "b"], columns="model", values="RR_mm_3d")
        d = np.log(w.depthpro / w.unidepth)
        P(f"{split} 兩模型 log(R–R_mm) 差：平均 {d.mean():+.3f}（×{np.exp(d.mean()):.2f}），LoA ±{1.96 * d.std():.3f}")

    txt = "\n".join(out)
    open(os.path.join(OUT_DIR, "report.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
