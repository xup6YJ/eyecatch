"""§10 全參數系統化檢查 — 閘門分數門檻與「眼睛在自身輪廓內」半徑（開發資料 = Animal-Pose test，ap10k keypoint）
(a) G_SCORE（雙眼 kp 分數）× G_NOSE（鼻 kp 分數）：正面度固定 0.90，看 precision / recall（正類 = GT 雙眼可見）
    以及與正面度聯合的 2-fold CV ×50（準則同正面度：recall ≥ 95% 下 precision 最高）
(b) 半徑：正確定位（誤差 < 0.5·IOD，即沒有點到另一隻眼）的 keypoint 誤差 / IOD 之第 95、99、99.9 百分位
用法: python tools/param_audit_gate.py
"""
import os, itertools
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SC = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
FR = np.round(np.arange(0.6, 1.21, 0.05), 2)


def load(sp):
    D = pd.read_csv(os.path.join(ROOT, "outputs", "exp_b" + ("" if sp == "sheep" else f"_{sp}"), "exp_b_per_sheep.csv"))
    return D[(D.pose == "ap10k") & (D.method == "kp")].reset_index(drop=True)


def pr(K, s, n, f):
    g = (K[["scL", "scR"]].min(axis=1) >= s) & (K.scN >= n) & (K.frontal >= f); y = K.gt_both.astype(bool)
    tp = (g & y).sum(); fp = (g & ~y).sum(); fn = (~g & y).sum()
    return tp / max(1, tp + fp), tp / max(1, tp + fn)


for sp in ("cat", "sheep"):
    K = load(sp); y = K.gt_both.astype(bool)
    print(f"\n===== [{sp}] n={len(K)}，GT 雙眼可見 {y.sum()}，不可見 {(~y).sum()} =====")
    print("GT 雙眼可見者的分數最小值: 眼 %.3f, 鼻 %.3f；GT 不可見者的分數中位: 眼 %.3f, 鼻 %.3f" % (
        K[y][["scL", "scR"]].min(axis=1).min(), K[y].scN.min(),
        K[~y][["scL", "scR"]].min(axis=1).median() if (~y).any() else np.nan, K[~y].scN.median() if (~y).any() else np.nan))
    T = pd.DataFrame([[f"{p:.1%}/{r:.1%}" for n in SC for p, r in [pr(K, s, n, 0.90)]] for s in SC],
                     index=[f"眼≥{s}" for s in SC], columns=[f"鼻≥{n}" for n in SC])
    print("(a) 正面度固定 0.90 時的 precision/recall："); print(T.to_string())
    rng = np.random.default_rng(0); picks, P, R = [], [], []
    grid = list(itertools.product(SC, SC, FR))
    for _ in range(50):
        idx = rng.permutation(len(K)); A, B = idx[: len(K) // 2], idx[len(K) // 2:]
        for tr, te in ((A, B), (B, A)):
            Kt = K.iloc[tr]; best = None
            for s, n, f in grid:
                p, r = pr(Kt, s, n, f)
                if r >= .95 and (best is None or p > best[0] or (p == best[0] and (s, n) == (0.5, 0.5))):
                    best = (p, (s, n, f))
            s, n, f = best[1]; p, r = pr(K.iloc[te], s, n, f); P.append(p); R.append(r); picks.append(f"眼{s}/鼻{n}")
    pk = pd.Series(picks).value_counts(normalize=True)
    print(f"聯合 2-fold CV ×50：held-out precision {np.mean(P):.1%}、recall {np.mean(R):.1%}；分數門檻被選中比例："
          + ", ".join(f"{k} {v:.0%}" for k, v in pk.head(5).items()))
    e = np.r_[K[y].eL, K[y].eR]; ok = e[e < 0.5]
    print(f"(b) 正確定位的 kp 誤差/IOD（n={len(ok)} 隻眼，排除 {len(e) - len(ok)} 個 ≥0.5）："
          f"p95 {np.percentile(ok, 95):.3f}、p99 {np.percentile(ok, 99):.3f}、max {ok.max():.3f}")
