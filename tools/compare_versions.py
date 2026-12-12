"""v3.1 vs v3.2 配對比較（準則見 ablation log §10.9）
主要：COCO val 人工 GT，質心 IOD 絕對相對誤差（同一隻貓配對；以圖片為單位 bootstrap）
次要：COCO train 翻轉一致性（同一批貓配對；以圖片為單位 bootstrap）
用法：python tools/compare_versions.py [v3.1] [v3.2]  -> outputs/compare_<a>_vs_<b>.txt
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A, B = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("v3.1", "v3.2")
rng = np.random.default_rng(0); NB = 2000
lines = []


def say(*x):
    s = " ".join(str(v) for v in x); print(s); lines.append(s)


def boot(df, col_a, col_b, stat=np.mean):
    """以 image_id 為單位重抽，回傳 (A 值, B 值, B−A, CI)"""
    imgs = df.image_id.unique(); g = {i: df[df.image_id == i] for i in imgs}
    d = []
    for _ in range(NB):
        s = pd.concat([g[i] for i in rng.choice(imgs, len(imgs))])
        d.append(stat(s[col_b]) - stat(s[col_a]))
    a, b = stat(df[col_a]), stat(df[col_b])
    return a, b, b - a, np.percentile(d, [2.5, 97.5])


def fmt(name, r, pct=True):
    a, b, d, (lo, hi) = r
    f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:.4f}")
    sig = "顯著" if (lo > 0 or hi < 0) else "不顯著"
    say(f"  {name}: {A} {f(a)} | {B} {f(b)} | 差（{B}−{A}）{d:+.2%}  95% CI [{lo:+.2%}, {hi:+.2%}] → {sig}")
    return lo > 0 or hi < 0, d


# ---------- 主要：val 人工 GT ----------
fa = pd.read_csv(os.path.join(ROOT, f"outputs/{A}_cat/final_test.csv")); fb = pd.read_csv(os.path.join(ROOT, f"outputs/{B}_cat/final_test.csv"))
M = fa.merge(fb, on=["ann_id", "image_id"], suffixes=("_a", "_b"))
M["err_a"] = M.centroid_iod_rel_a.abs(); M["err_b"] = M.centroid_iod_rel_b.abs()
say(f"===== 主要指標：COCO val 人工 GT，質心 IOD 絕對相對誤差（配對）=====")
P = M[M.gt_both_a & M.gate_a.astype(bool) & M.gate_b.astype(bool)].dropna(subset=["err_a", "err_b"])
say(f"主要子集（兩版都通過閘門、GT 雙眼可見）：{len(P)} 隻、{P.image_id.nunique()} 張")
sig1, d1 = fmt("IOD MAPE", boot(P, "err_a", "err_b"))
Q = M[M.gt_both_a & M.detected_a].dropna(subset=["err_a", "err_b"])
say(f"輔助子集（所有 GT 雙眼可見且偵測到，不經閘門）：{len(Q)} 隻、{Q.image_id.nunique()} 張")
fmt("IOD MAPE", boot(Q, "err_a", "err_b"))
ch = Q[(Q.err_a - Q.err_b).abs() > 0.02][["image_id", "ann_id", "err_a", "err_b", "gate_a"]]
say("  誤差改變 > 2 個百分點的貓：" + "; ".join(f"{r.image_id}/{r.ann_id} {r.err_a:.1%}→{r.err_b:.1%}{'（通過閘門）' if r.gate_a else '（未通過閘門）'}" for r in ch.itertuples()))

# ---------- 次要：train 翻轉一致性 ----------
pa = pd.read_csv(os.path.join(ROOT, f"outputs/{A}_cat/per_animal.csv")); pb = pd.read_csv(os.path.join(ROOT, f"outputs/{B}_cat/per_animal.csv"))
k = ["split", "image_id", "animal"]
T = pa.merge(pb, on=k, suffixes=("_a", "_b"))
T = T[(T.split == "train2017") & T.measurable_a & T.measurable_b]
T = T.dropna(subset=["flip_LR_fail_centroid_a", "flip_LR_fail_centroid_b", "flip_IOD_rel_centroid_a", "flip_IOD_rel_centroid_b"])
for c in ("a", "b"):
    T[f"sw_{c}"] = T[f"flip_LR_fail_centroid_{c}"].astype(float)
say(f"\n===== 次要指標：COCO train 翻轉一致性（兩版都可量測的同一批貓）=====")
say(f"{len(T)} 隻、{T.image_id.nunique()} 張")
sig2, d2 = fmt("左右錯置率（質心）", boot(T, "sw_a", "sw_b"))
fmt("翻轉後 IOD 相對差（平均）", boot(T, "flip_IOD_rel_centroid_a", "flip_IOD_rel_centroid_b"))

# ---------- 描述 ----------
say("\n===== 描述（不參與判定）=====")
for v, pp in ((A, pa), (B, pb)):
    Pp = pd.read_csv(os.path.join(ROOT, f"outputs/{v}_cat/pairs.csv"))
    say(f"{v}: 可量測 {int(pp.measurable.sum())} 隻、R–R 配對 {int(Pp.both_measurable.sum())} 對")

# ---------- 判定 ----------
say("\n===== 判定（依 §10.9 事前規則）=====")
if sig1:
    w = B if d1 < 0 else A; say(f"規則 1：主要指標顯著 → {w} 勝出")
elif sig2:
    w = B if d2 < 0 else A; say(f"規則 1 不顯著；規則 2：左右錯置顯著 → {w} 勝出")
else:
    w = B; say(f"規則 1、2 都不顯著 → 打平，依「文獻能給做法就照文獻」選 {B}")
open(os.path.join(ROOT, f"outputs/compare_{A}_vs_{B}.txt"), "w").write("\n".join(lines) + "\n")
