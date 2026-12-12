"""§7.3：最終測試 4 個成功案例的右眼距離（R–R），像素（人工 GT vs 預測）與毫米估計（兩個深度模型）
-> docs/figs/rr_mm_success_cases.jpg
需要：outputs/<VER>_cat/final_test_pairs.csv、METRIC_OUT_DIR（tools/metric_distance_eval.py 的輸出）、
      METRIC_DEPTH_DIR（深度推論 npz）、data/coco/val_ge2 原圖
用法：METRIC_DEPTH_DIR=... METRIC_OUT_DIR=... python tools/make_rr_mm_fig.py
"""
import os
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VER = os.environ.get("PIPELINE_VERSION", "v3.1")
MDIR = os.environ["METRIC_DEPTH_DIR"]
MOUT = os.environ["METRIC_OUT_DIR"]
IDS = [402473, 413395, 551815, 555705]
MODELS = [("depthpro", "Depth Pro (selected)"), ("unidepth", "UniDepth v2")]
COLS = ["#00e5ff", "#ffea00"]
BOX = dict(boxstyle="round,pad=0.35", fc=(0, 0, 0, 0.72), ec="none")

fp = pd.read_csv(os.path.join(ROOT, f"outputs/{VER}_cat/final_test_pairs.csv"))
pc = pd.read_csv(os.path.join(MOUT, "per_cat_mm.csv")); pr = pd.read_csv(os.path.join(MOUT, "pairs_mm.csv"))
pc = pc[(pc.split == "val2017") & (pc.eye_def == "centroid")]; pr = pr[(pr.split == "val2017") & (pr.eye_def == "centroid")]


def text(ax, main, sub):
    ax.text(0.02, 0.03, main + "\n" + sub, transform=ax.transAxes, ha="left", va="bottom", color="white",
            fontsize=12, fontweight="bold", linespacing=1.35, bbox=BOX)


fig, axs = plt.subplots(len(IDS), 3, figsize=(15, 3.9 * len(IDS)))
for r, iid in enumerate(IDS):
    im = cv2.cvtColor(cv2.imread(os.path.join(ROOT, "data/coco/val_ge2", f"{iid:012d}.jpg")), cv2.COLOR_BGR2RGB)
    cats = pc[(pc.image_id == iid) & (pc.model == "depthpro")].sort_values("animal")
    pts = [(a.Rx, a.Ry) for _, a in cats.iterrows()]
    g = fp[(fp.image_id == iid) & (fp.both_gate == True)].iloc[0]  # noqa: E712
    ds = {m: np.load(os.path.join(MDIR, m, f"{iid}.npz"))["depth"].astype(np.float32) for m, _ in MODELS}
    lo, hi = np.percentile(np.concatenate([d.ravel() for d in ds.values()]), [2, 98])
    for c in range(3):
        ax = axs[r, c]
        if c == 0:
            ax.imshow(im)
        else:
            d = ds[MODELS[c - 1][0]]
            ax.imshow(np.clip((1 / d - 1 / hi) / (1 / lo - 1 / hi), 0, 1), cmap="magma")
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], "-", color="#ffea00", lw=2.5)
        for k, (x, y) in enumerate(pts):
            ax.plot(x, y, "o", color=COLS[k], ms=9, mec="k", mew=1.2)
            ax.annotate("AB"[k], (x, y), xytext=(8, -8), textcoords="offset points", color=COLS[k], fontsize=12,
                        fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc=(0, 0, 0, 0.6), ec="none"))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    text(axs[r, 0], f"R-R  GT {g.rr_gt:.0f} px  ·  pred {g.centroid_rr:.0f} px", f"pixel error {abs(g.centroid_rr_rel):.1%}")
    for c, (m, _) in enumerate(MODELS, 1):
        q = pr[(pr.image_id == iid) & (pr.model == m)].iloc[0]
        z = pc[(pc.image_id == iid) & (pc.model == m)].sort_values("animal")["Z_r0.5"].tolist()
        text(axs[r, c], f"R-R ≈ {q.RR_mm_3d / 10:.0f} cm", f"depth A {z[0]:.2f} m · B {z[1]:.2f} m (Δ {abs(z[0] - z[1]) * 100:.0f} cm)")
    axs[r, 0].text(-0.04, 0.5, f"COCO val {iid}", transform=axs[r, 0].transAxes, rotation=90, ha="right", va="center", fontsize=10)
for c, n in enumerate(["Image: right-eye distance in pixels", *[n for _, n in MODELS]]):
    axs[0, c].set_title(n, fontsize=14, fontweight="bold", pad=10)
fig.text(0.5, 0.995, "The 4 successful final-test cases. Dots = right eyes (A, B); yellow line = right eye to right eye. "
         "No real-world distance GT exists for cats: mm values are estimates. Depth shown as 1/Z (bright = near).",
         ha="center", va="top", fontsize=10, color="#444")
fig.tight_layout(rect=(0.01, 0, 1, 0.985), h_pad=1.2, w_pad=0.6)
out = os.path.join(ROOT, "docs/figs/rr_mm_success_cases.jpg")
fig.savefig(out, dpi=85); plt.close(fig)
print("->", out)
