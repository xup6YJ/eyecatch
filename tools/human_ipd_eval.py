"""
人類瞳距當尺的評估（準則見 docs/metric_distance.md §7）

輸入：outputs/metric_depth/human_faces.csv、outputs/metric_depth_human/<model>/<image_id>.npz
輸出：outputs/metric_depth_human/human_ipd_mm.csv、report.txt
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = os.path.join(HERE, "outputs/metric_depth_human")
MODELS = ["depthpro", "unidepth"]
REF, BIO_SD = 63.0, 0.06
rng = np.random.default_rng(0)


def disk_median(depth, cx, cy, r):
    H, W = depth.shape
    yy, xx = np.ogrid[:H, :W]
    v = depth[(xx - cx) ** 2 + (yy - cy) ** 2 <= max(r, 1.5) ** 2].astype(np.float64)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.median(v)) if len(v) else np.nan


def robust_sd(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def boot_median_ci(v, n=2000):
    v = np.asarray(v)
    b = [np.median(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def main():
    faces = pd.read_csv(os.path.join(HERE, "outputs/metric_depth/human_faces.csv"))
    rows = []
    for img_id, g in faces.groupby("image_id"):
        dz = {m: np.load(os.path.join(MD, m, f"{img_id}.npz")) for m in MODELS}
        for _, r in g.iterrows():
            mid = ((r.Lx + r.Rx) / 2, (r.Ly + r.Ry) / 2)
            for m in MODELS:
                depth = dz[m]["depth"].astype(np.float32); f = float(dz[m]["f_px"])
                Z = disk_median(depth, *mid, 0.5 * r.IPD_px)
                rows.append(dict(subset=r.subset, image_id=img_id, ann_id=r.ann_id, model=m,
                                 frontal_ratio=r.frontal_ratio, IPD_px=r.IPD_px, f_px=f, Z_m=Z,
                                 IPD_mm=r.IPD_px * Z / f * 1000))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(MD, "human_ipd_mm.csv"), index=False)

    out = []; P = out.append
    P(f"人類瞳距當尺（參考 {REF} mm；生物變異假設 log SD {BIO_SD}）")
    h2 = df[df.subset == "H2"].copy()
    q = h2[h2.model == MODELS[0]].frontal_ratio.quantile([.25, .5, .75]).values
    h2["fq"] = np.digitize(h2.frontal_ratio, q) + 1  # 1..4，4 = 最正面
    P(f"\n## H2 一般場景（{h2.ann_id.nunique()} 張臉 / {h2.image_id.nunique()} 張圖）；正面度四分位切點 {np.round(q, 2)}")
    for m in MODELS:
        s = h2[h2.model == m]
        P(f"\n{m}")
        for k in range(1, 5):
            v = s[s.fq == k].IPD_mm
            P(f"  Q{k}{'（最正面）' if k == 4 else ''}: n={len(v)}  中位 {v.median():.1f} mm  "
              f"（×{v.median() / REF:.2f}）")
        top = s[s.fq == 4].IPD_mm.values
        lo, hi = boot_median_ci(top)
        sd = robust_sd(np.log(top)); meas = np.sqrt(max(sd ** 2 - BIO_SD ** 2, 0))
        ok = 0.9 * REF <= np.median(top) <= 1.1 * REF
        P(f"  ▶ 最正面四分位：中位 {np.median(top):.1f} mm [95% CI {lo:.1f}, {hi:.1f}]，尺度偏差 ×{np.median(top) / REF:.2f} → "
          f"{'通過' if ok else '未通過'}（56.7–69.3）")
        P(f"  ▶ log(IPD_mm) 穩健 SD {sd:.3f} → 扣除生物變異後的單張換算誤差 ≈ {meas:.3f}（約 ±{(np.exp(meas) - 1) * 100:.0f}%）")
        P(f"  全部：中位 {s.IPD_mm.median():.1f} mm；5–95% [{s.IPD_mm.quantile(.05):.1f}, {s.IPD_mm.quantile(.95):.1f}]")
        # 誤差與距離 / 臉大小的關係
        c = np.corrcoef(np.log(s.IPD_px), np.log(s.IPD_mm / REF))[0, 1]
        P(f"  corr(log IPD_px, log 尺度偏差) = {c:+.2f}（臉越大/越近是否偏差不同）")
    w = h2.pivot_table(index="ann_id", columns="model", values=["IPD_mm", "f_px", "Z_m"])
    d = np.log(w[("IPD_mm", "depthpro")] / w[("IPD_mm", "unidepth")])
    P(f"\n兩模型 log(IPD_mm) 差：平均 {d.mean():+.3f}（×{np.exp(d.mean()):.2f}）——貓上為 −0.41（×0.67）")

    h1 = df[df.subset == "H1"]
    P(f"\n## H1 同場景（貓圖中的人臉，只描述）")
    for m in MODELS:
        s = h1[h1.model == m]
        P(f"{m:9s} n={len(s)}  IPD_mm 中位 {s.IPD_mm.median():.1f}  值 {np.round(np.sort(s.IPD_mm.values), 0).tolist()}")
    txt = "\n".join(out)
    open(os.path.join(MD, "report.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
