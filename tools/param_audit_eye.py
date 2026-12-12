"""§10 — 分析 tools/param_audit_gpu.py 的輸出
(1) 眼睛 mask 選擇規則：面積上限 × 是否要求含 kp × 選法（最高分 / 最小 / 最大），準則 NME（失敗以 kp 代替）+ 2-fold CV ×50
(2) 最小 IOD：縮小影像後 IOD MAPE 與 NME 隨像素數的變化；準則 = IOD MAPE ≤ 原解析度 × 1.5 的最小 IOD
用法: SPECIES=cat python tools/param_audit_eye.py
"""
import os, itertools
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SP = os.environ.get("SPECIES", "cat")
C = pd.read_csv(os.path.join(ROOT, "outputs/param_audit", f"{SP}_eye_candidates.csv"))
CAPS = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, np.inf]
RULES = list(itertools.product(CAPS, [True, False], ["max_score", "smallest", "largest"]))
eyes = C.groupby(["ann_id", "side"])
keys = list(eyes.groups); ann = np.array([k[0] for k in keys])
kp_err = np.array([eyes.get_group(k).kp_err.iloc[0] for k in keys])


def apply(cap, need_kp, how):
    out = np.empty(len(keys)); ok = np.zeros(len(keys), bool)
    for j, k in enumerate(keys):
        g = eyes.get_group(k); g = g[(g.area > 0) & (g.area_ratio <= cap)]
        if need_kp: g = g[g.contains_kp]
        if len(g):
            row = g.loc[g.score.idxmax()] if how == "max_score" else (g.loc[g.area.idxmin()] if how == "smallest" else g.loc[g.area.idxmax()])
            out[j], ok[j] = row.err, True
        else:
            out[j] = kp_err[j]                                  # fallback = keypoint
    return out, ok


E, OK = {}, {}
for r in RULES:
    E[r], OK[r] = apply(*r)
cur = (1.2, True, "max_score")
tab = pd.DataFrame([dict(面積上限=r[0], 須含kp=r[1], 選法=r[2], NME=E[r].mean(), 成功率=OK[r].mean()) for r in RULES]).sort_values("NME")
print(f"[{SP}] {len(set(ann))} 隻、{len(keys)} 隻眼；keypoint NME = {kp_err.mean():.4f}；目前規則 NME = {E[cur].mean():.4f}（成功率 {OK[cur].mean():.1%}）")
print("前 10 名規則："); print(tab.head(10).round(4).to_string(index=False))
# 2-fold CV ×50（以動物為單位切）
rng = np.random.default_rng(0); uid = np.unique(ann); res, picks = [], []
for _ in range(50):
    p = rng.permutation(uid); A = set(p[: len(p) // 2])
    m = np.array([a in A for a in ann])
    for tr in (m, ~m):
        best = min(RULES, key=lambda r: E[r][tr].mean()); res.append((E[best][~tr].mean(), E[cur][~tr].mean())); picks.append(best)
R = np.array(res); pk = pd.Series([f"上限{b[0]}/{'含kp' if b[1] else '不限'}/{b[2]}" for b in picks]).value_counts(normalize=True)
print(f"2-fold CV ×50：選出規則的 held-out NME {R[:,0].mean():.4f} vs 目前規則 {R[:,1].mean():.4f}（差 {R[:,1].mean()-R[:,0].mean():+.4f}，SD {np.std(R[:,1]-R[:,0]):.4f}）")
print("被選中的規則：", ", ".join(f"{k} {v:.0%}" for k, v in pk.head(5).items()))
d = E[cur] - E[min(RULES, key=lambda r: E[r].mean())]
B = [rng.integers(0, len(d), len(d)) for _ in range(2000)]
print(f"目前規則 − 全資料最佳規則：ΔNME {d.mean():+.4f}，95% CI [{np.percentile([d[b].mean() for b in B], 2.5):+.4f}, {np.percentile([d[b].mean() for b in B], 97.5):+.4f}]")
print("方框最小半邊長 3 px 被觸發的眼睛數（原解析度）：", int((C.drop_duplicates(['ann_id']).half <= 3.0).sum()))

# (2) 解析度 —— 配對比較：同一批動物（原始 IOD > 目標值者）在原解析度 vs 縮小後
S = pd.read_csv(os.path.join(ROOT, "outputs/param_audit", f"{SP}_resolution.csv"))
nat = S[S.target == "native"].set_index("ann_id")
print(f"\n(2) 解析度（配對：同一批動物原解析度 vs 縮小；原解析度 IOD 中位 {nat.iod_gt_px.median():.0f} px）")
rng2 = np.random.default_rng(1); rows = []
for t in ["40", "30", "25", "20", "15", "12", "10", "8"]:
    X = S[S.target.astype(str) == t].set_index("ann_id"); N = nat.loc[X.index]
    r = dict(目標IOD=int(t), n=len(X))
    for how, col in (("kp", "kp"), ("質心", "centroid")):
        a_, b_ = X[f"{col}_iod_rel"].abs(), N[f"{col}_iod_rel"].abs(); d = (a_ - b_).dropna().values
        bs = [d[rng2.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        r[f"{how}_MAPE_原"] = b_.mean(); r[f"{how}_MAPE_縮"] = a_.mean(); r[f"{how}_比值"] = a_.mean() / b_.mean()
        r[f"{how}_ΔCI"] = f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
    r["質心成功率"] = X.centroid_nme.notna().mean(); rows.append(r)
T = pd.DataFrame(rows); print(T.round(4).to_string(index=False))
for how in ("kp", "質心"):
    okk = T[T[f"{how}_比值"] <= 1.5]
    # 由大到小，第一個超過 1.5 倍之前的最小值
    bad = T[T[f"{how}_比值"] > 1.5].目標IOD
    lim = (bad.max() if len(bad) else None)
    print(f"[{how}] 縮小後 MAPE ≤ 原解析度 × 1.5 的最小 IOD：{okk.目標IOD.min()} px" + (f"（{lim} px 已超過）" if lim else ""))
