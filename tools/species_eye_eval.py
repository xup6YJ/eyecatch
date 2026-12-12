"""各物種眼睛可量測性比較 (以 val2017 ≥2 動物圖的推論結果; 物種 = Mask2Former 預測類別)"""
import os, pandas as pd, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SUB = "" if os.environ.get("COCO_SPLIT", "val2017") == "val2017" else os.environ["COCO_SPLIT"] + "_"
A = pd.read_csv(os.path.join(ROOT, "outputs", SUB + "per_animal.csv"))
m = "ap10k"
A["big"] = A[["bbox_w", "bbox_h"]].min(axis=1) >= 64
A["eye_score_min"] = A[[f"{m}_left_kp_score", f"{m}_right_kp_score"]].min(axis=1)
A["mask_ok"] = A[f"{m}_IOD_centroid"].notna()
g = A.groupby("category")
gate = A[A[f"{m}_gate"]]
gg = gate.groupby("category")
# 同一張圖 ≥2 隻同物種皆通過閘門 -> 可做「每隻雙眼距離 + 兩隻右眼距離」的完整題目
per_img = gate.groupby(["image_id", "category"]).size().reset_index(name="n")
imgs_any = A.groupby(["image_id", "category"]).size().reset_index(name="n")
T = pd.DataFrame({
    "預測動物數": g.size(),
    "大隻(短邊≥64)%": g["big"].mean(),
    "雙眼kp偵出%": g[f"{m}_IOD_kp"].apply(lambda x: x.notna().mean()),
    "眼kp分數中位": g["eye_score_min"].median(),
    "正面度中位": g[f"{m}_frontal_ratio"].median(),
    "閘門通過%": g[f"{m}_gate"].mean(),
    "閘門通過%(大隻)": A[A.big].groupby("category")[f"{m}_gate"].mean(),
    "通過者:翻轉IOD差中位": gg[f"{m}_kp_flip_IOD_rel"].median(),
    "通過者:左右錯置%": gg[f"{m}_kp_flip_LR_fail"].apply(lambda x: x.dropna().astype(bool).mean()),
    "通過者:SAM眼mask成功%": gg["mask_ok"].mean(),
    "通過者:IOD px中位": gg[f"{m}_IOD_kp"].median(),
    "有≥2隻同種的圖": imgs_any[imgs_any.n >= 2].groupby("category").size(),
    "≥2隻同種皆通過的圖": per_img[per_img.n >= 2].groupby("category").size(),
}).fillna(0)
T["完整可量測圖%"] = T["≥2隻同種皆通過的圖"] / T["有≥2隻同種的圖"].replace(0, np.nan)
T.to_csv(os.path.join(ROOT, "outputs", SUB + "species_eye_eval.csv"))
with pd.option_context("display.width", 300, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
    print(T.sort_values("閘門通過%", ascending=False).T.to_string())
