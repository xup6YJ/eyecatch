"""比較不同 K 的 K-fold CV 用於「選 (SAM 設定, 方框大小)」的結果 (實驗 B 的模型選擇)
每次重複: 每隻動物恰好被當成 held-out 一次 → held-out NME 為所有動物的平均, 不同 K 可直接比較。
用法: SPECIES=cat HALVES=0.10,0.15,0.20,0.25,0.30 python tools/cv_k_compare.py
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "sheep")
SUF = "" if SPECIES == "sheep" else f"_{SPECIES}"
HALVES = [float(h) for h in os.environ.get("HALVES", "0.10,0.15,0.20,0.30").split(",")]
DIRS = {h: ("exp_b" if h == 0.30 else f"exp_b_half{h:.2f}") + SUF for h in HALVES}
frames = []
for h, d in DIRS.items():
    X = pd.read_csv(os.path.join(ROOT, "outputs", d, "exp_b_per_sheep.csv"))
    X = X[(X.pose == "ap10k") & X.gt_both]; X["half"] = h; frames.append(X)
D = pd.concat(frames); D["e"] = (D.eL + D.eR) / 2
kp = D[(D.method == "kp") & (D.half == 0.30)].set_index("idx").e
cands = [(m, h) for m in ["samH_multi", "samH_single", "sam2_multi", "sam2_single"] for h in DIRS]
# 每隻動物 × 每個候選設定的誤差矩陣 (SAM 失敗以 keypoint 代替 = 部署時的 fallback)
E = np.stack([D[(D.method == m) & (D.half == h)].set_index("idx").e.reindex(kp.index).fillna(kp).values for m, h in cands], 1)
k = kp.values; n = len(k)
names = [f"{m}@{h:.2f}" for m, h in cands]
full_best = E.mean(0).argmin()
print(f"[{SPECIES}] n={n} 隻, 候選設定 {len(cands)} 個")
print(f"在全部資料上選 + 在全部資料上評 (樂觀): {names[full_best]} NME={E.mean(0).min():.4f}   keypoint={k.mean():.4f}")
rng = np.random.default_rng(0)
rows = []
for K, reps in ((2, 50), (4, 50), (5, 50), (10, 50), (n, 1)):
    tot, pick = [], []
    for r in range(reps):
        p = rng.permutation(n); folds = np.array_split(p, K); pred = np.empty(n)
        for f in folds:
            tr = np.setdiff1d(p, f, assume_unique=True)
            b = E[tr].mean(0).argmin(); pick.append(names[b]); pred[f] = E[f, b]
        tot.append(pred.mean())
    tot = np.array(tot); pk = pd.Series(pick).value_counts(normalize=True)
    rows.append(dict(K="LOO" if K == n else K, 訓練比例=f"{(K-1)/K:.0%}", 每折測試隻數=n // K,
                     held_out_NME=round(tot.mean(), 4), 重複間SD=round(tot.std(), 4) if reps > 1 else np.nan,
                     樂觀偏差=round(tot.mean() - E.mean(0).min(), 4),
                     最常選中=f"{pk.index[0]} ({pk.iloc[0]:.0%})", 第二=f"{pk.index[1]} ({pk.iloc[1]:.0%})" if len(pk) > 1 else "",
                     改善vs_kp=f"{1 - tot.mean() / k.mean():.1%}"))
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(pd.DataFrame(rows).to_string(index=False))
