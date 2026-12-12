"""比較不同 K 的 K-fold CV 用於選「正面度門檻」(可量測性閘門), Animal-Pose GT
準則同 tools/gate_sweep.py: 在 recall ≥ 0.95 下最大化 precision (正類 = GT 雙眼可見)
每次重複: 每隻動物用「不含自己那一折」選出的門檻判定 → 合併算 held-out precision / recall
用法: SPECIES=sheep python tools/gate_cv_k_compare.py
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "sheep")
d = "exp_b" + ("" if SPECIES == "sheep" else f"_{SPECIES}")
D = pd.read_csv(os.path.join(ROOT, "outputs", d, "exp_b_per_sheep.csv"))
K = D[(D.pose == "ap10k") & (D.method == "kp")].reset_index(drop=True)
base = ((K[["scL", "scR"]].min(axis=1) >= .5) & (K.scN >= .5)).values
fr, y = K.frontal.values, K.gt_both.values.astype(bool)
TH = np.round(np.arange(0.6, 1.61, 0.05), 2)
n = len(K)


def pr(g, yy):
    tp = (g & yy).sum(); fp = (g & ~yy).sum(); fn = (~g & yy).sum()
    return tp / max(1, tp + fp), tp / max(1, tp + fn)


def pick(ix):
    best = None
    for t in TH:
        p, r = pr(base[ix] & (fr[ix] >= t), y[ix])
        if r >= .95 and (best is None or p > best[1]):
            best = (t, p)
    return best[0] if best else TH[0]


t_all = pick(np.arange(n)); p_all, r_all = pr(base & (fr >= t_all), y)
print(f"[{SPECIES}] n={n} 隻（GT 雙眼可見 {y.sum()}）；全部資料上選 + 評（樂觀）: 門檻 {t_all:.2f}, precision {p_all:.1%}, recall {r_all:.1%}")
rng = np.random.default_rng(0); rows = []
for Kf, reps in ((2, 50), (4, 50), (5, 50), (10, 50), (n, 1)):
    P, R, T = [], [], []
    for _ in range(reps):
        perm = rng.permutation(n); g = np.zeros(n, bool)
        for f in np.array_split(perm, Kf):
            tr = np.setdiff1d(perm, f, assume_unique=True); t = pick(tr); T.append(t)
            g[f] = base[f] & (fr[f] >= t)
        p, r = pr(g, y); P.append(p); R.append(r)
    T = pd.Series(T).value_counts(normalize=True).sort_index()
    rows.append(dict(K="LOO" if Kf == n else Kf, 訓練比例=f"{(Kf-1)/Kf:.0%}",
                     precision=f"{np.mean(P):.1%}" + (f" ±{np.std(P):.1%}" if reps > 1 else ""),
                     recall=f"{np.mean(R):.1%}" + (f" ±{np.std(R):.1%}" if reps > 1 else ""),
                     選出門檻分布=", ".join(f"{t:.2f}:{v:.0%}" for t, v in T.items() if v >= 0.02)))
with pd.option_context("display.width", 250, "display.max_colwidth", 80):
    print(pd.DataFrame(rows).to_string(index=False))
