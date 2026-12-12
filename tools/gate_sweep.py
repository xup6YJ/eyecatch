"""以 Animal-Pose GT 掃描正面度門檻 (ap10k)，2-fold 交叉驗證避免在測試集上調參
正類 = GT 雙眼可見。選門檻準則: 在 recall ≥ 0.95 下最大化 precision。"""
import os, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = pd.read_csv(os.path.join(ROOT, "outputs/exp_b/exp_b_per_sheep.csv"))
K = D[(D.pose == "ap10k") & (D.method == "kp")].copy()
base = (K[["scL", "scR"]].min(axis=1) >= .5) & (K.scN >= .5)        # 其他閘門條件 (IOD≥15 在此資料全部滿足)
K["base"] = base
TH = np.round(np.arange(0.6, 1.61, 0.05), 2)


def pr(X, t):
    g = X.base & (X.frontal >= t)
    tp = (g & X.gt_both).sum(); fp = (g & ~X.gt_both).sum(); fn = (~g & X.gt_both).sum()
    return tp / max(1, tp + fp), tp / max(1, tp + fn), g.sum()


print("全資料掃描 (僅供觀察):")
print(" th   precision recall  通過數")
for t in TH:
    p, r, n = pr(K, t); print(f"{t:4.2f}  {p:8.1%} {r:7.1%} {n:6d}")


def pick(X):
    best = None
    for t in TH:
        p, r, _ = pr(X, t)
        if r >= .95 and (best is None or p > best[1]):
            best = (t, p)
    return best[0]


rng = np.random.default_rng(0)
res = []
for rep in range(20):
    idx = rng.permutation(len(K)); A, B = K.iloc[idx[: len(K) // 2]], K.iloc[idx[len(K) // 2:]]
    for tr, te in ((A, B), (B, A)):
        t = pick(tr); p, r, _ = pr(te, t); res.append((t, p, r))
R = np.array(res)
print(f"\n2-fold CV ×20 次: 選出門檻 中位 {np.median(R[:,0]):.2f} (範圍 {R[:,0].min():.2f}~{R[:,0].max():.2f}); "
      f"held-out precision {R[:,1].mean():.1%}±{R[:,1].std():.1%}, recall {R[:,2].mean():.1%}±{R[:,2].std():.1%}")
p, r, _ = pr(K, 0.8); print(f"對照 原門檻 0.80: precision {p:.1%}, recall {r:.1%}")
