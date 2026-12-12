"""實驗 B 統計: (1) 配對 bootstrap: SAM 質心 vs keypoint 的眼睛誤差差距 95% CI
(2) 2-fold CV: 在一半資料上選 (SAM 設定, 方框大小), 在另一半報告, 避免在測試集上調參"""
import os, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "sheep")
SUF = "" if SPECIES == "sheep" else f"_{SPECIES}"
HALVES = [float(h) for h in os.environ.get("HALVES", "0.10,0.15,0.20,0.30").split(",")]
DIRS = {h: ("exp_b" if h == 0.30 else f"exp_b_half{h:.2f}") + SUF for h in HALVES}
print(f"species={SPECIES} halves={HALVES}")
frames = []
for h, d in DIRS.items():
    X = pd.read_csv(os.path.join(ROOT, "outputs", d, "exp_b_per_sheep.csv"))
    X = X[(X.pose == "ap10k") & X.gt_both]; X["half"] = h; frames.append(X)
D = pd.concat(frames)
D["e"] = (D.eL + D.eR) / 2; D["iod_abs"] = D.iod_rel.abs()
kp = D[(D.method == "kp") & (D.half == 0.30)].set_index("idx")
cands = [(m, h) for m in ["samH_multi", "samH_single", "sam2_multi", "sam2_single"] for h in DIRS]
rng = np.random.default_rng(0)


def table(m, h):
    return D[(D.method == m) & (D.half == h)].set_index("idx")


print("(1) 配對 bootstrap (逐隻羊, 2000 次; 失敗者以 keypoint 代替 = 實際部署的 fallback 行為)")
for m, h in [(m, h) for m in ("sam2_multi", "sam2_single", "samH_single") for h in HALVES]:
    S = table(m, h).reindex(kp.index)
    e_s = S.e.fillna(kp.e); a_s = S.iod_abs.fillna(kp.iod_abs)       # fallback
    de, da = (e_s - kp.e).values, (a_s - kp.iod_abs).values
    B = [rng.integers(0, len(de), len(de)) for _ in range(2000)]
    ce = np.percentile([de[b].mean() for b in B], [2.5, 97.5]); ca = np.percentile([da[b].mean() for b in B], [2.5, 97.5])
    print(f"  {m:11s} half={h:.2f}: ΔNME={de.mean():+.4f} CI[{ce[0]:+.4f},{ce[1]:+.4f}] | "
          f"Δ|IOD err|={da.mean():+.4f} CI[{ca[0]:+.4f},{ca[1]:+.4f}]  (負=比 keypoint 好; 成功率 {S.e.notna().mean():.1%})")

print("\n(2) 2-fold CV ×50: 在訓練半選 NME 最低的 (設定, 方框)，在測試半報告 (失敗以 keypoint 代替)")
res, picks = [], []
idx = kp.index.values
for r in range(50):
    p = rng.permutation(idx); A, Bh = p[: len(p) // 2], p[len(p) // 2:]
    for tr, te in ((A, Bh), (Bh, A)):
        best = min(cands, key=lambda c: table(*c).reindex(tr).e.fillna(kp.e.reindex(tr)).mean())
        S = table(*best).reindex(te)
        res.append((S.e.fillna(kp.e.reindex(te)).mean(), kp.e.reindex(te).mean(),
                    S.iod_abs.fillna(kp.iod_abs.reindex(te)).mean(), kp.iod_abs.reindex(te).mean()))
        picks.append(f"{best[0]}@{best[1]:.2f}")
R = np.array(res)
print(f"  held-out NME: SAM 質心 {R[:,0].mean():.4f}±{R[:,0].std():.4f}  vs keypoint {R[:,1].mean():.4f}±{R[:,1].std():.4f}")
print(f"  held-out IOD MAPE: SAM 質心 {R[:,2].mean():.2%}  vs keypoint {R[:,3].mean():.2%}")
print("  被選中的設定:", pd.Series(picks).value_counts().to_dict())
