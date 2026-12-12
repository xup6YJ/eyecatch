# EyeCatch — COCO 多隻貓的輪廓 / 眼睛分割與雙眼距離量測

GitHub：<https://github.com/xup6YJ/eyecatch>

## 快速開始（3 步驟）

> 需求：Linux、**NVIDIA GPU**（顯示記憶體 ≥ 8 GB；實測約 5 GB）、Docker 與 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)、約 14 GB 磁碟空間（映像約 7.3 GB + 模型 5 GB）。

```bash
git clone https://github.com/xup6YJ/eyecatch.git && cd eyecatch
docker compose up --build
```

看到 `Application startup complete` 後，用瀏覽器開啟 **<http://localhost:8000/>**，以測試帳號登入：

| 帳號 | 密碼 |
|---|---|
| `demo` | `eyecatch-demo` |

- 第一次啟動會**自動下載模型**（約 5 GB 到 `./models`，含公制估計用的 Depth Pro 1.9 GB；需數分鐘），之後啟動不會再下載。
- 沒有 GPU 時會直接顯示錯誤並停止（見 [§5 疑難排解](#5-docker-部署)）。
- API 文件：<http://localhost:8000/docs>；可用 `samples/images/` 的圖片測試。

## 1. 專案介紹

這個專案把影像分割模型的輸出用在**量測**（metrology）上：

1. 從 COCO 2017 挑出有 **≥2 隻同種動物** 的圖片。本專案選**貓**（羊作為對照物種，理由見 [§7.4](#74-物種選擇為什麼是貓)）。
2. 用分割模型框出每隻動物的**輪廓**與**眼睛**。
3. 量測每隻動物的**雙眼距離**（IOD，inter-ocular distance）。
4. 量測任兩隻動物的**右眼距離**（R–R）。
   - 以上距離以**像素**為主要結果；另以單目度量深度模型 Depth Pro 估計**公分 / 毫米**（[§7.10](#710-公制距離mm估計深度模型比較)），附不確定度。
5. 說明使用的模型、選擇理由與評估公式（[§7 消融實驗](#7-消融實驗-ablation-study)）。
6. 說明量測方式、公式與驗證方法（[§8 構思整理](#8-構思整理)）。

量測慣例：
- 單位以**像素**為主。**mm 為估計值**：由 Depth Pro 從單張照片估出深度與焦距後換算，貓的雙眼距離單張約 ±13%（驗證與限制見 [§7.10](#710-公制距離mm估計深度模型比較)、[§9](#9-已知限制)）。
- 「左右」指**動物自身的解剖學左右**。貓正面朝鏡頭時，右眼在畫面左側。
- 眼睛中心同時報告兩種定義：ViTPose keypoint（`kp`）與 SAM 2 眼睛 mask 質心（`centroid`），兩者不混用。

<p align="center"><img src="samples/vis/val2017_39769.jpg" width="48%"> <img src="samples/vis/val2017_413395.jpg" width="48%"></p>

## 2. 技術棧

| 類別 | 使用 |
|---|---|
| 語言 / 框架 | Python 3.11、PyTorch 2.4.1（CUDA 12.1） |
| 動物偵測與實例分割 | Ultralytics **YOLO11x-seg**（8.4.234） |
| 輪廓精修、眼睛分割 | **SAM 2.1-L**（ultralytics `SAM2Predictor`） |
| 眼睛 / 鼻子定位 | **ViTPose++-H** + AP-10K 動物 head（transformers 4.49 `VitPoseForPoseEstimation`） |
| 公制估計（mm） | **Depth Pro**（Apple；單張影像估度量深度與焦距，`depth_pro` commit `9e65e4d`、timm 1.0.32） |
| 資料與評估 | pycocotools、NumPy、SciPy（匈牙利配對）、pandas |
| API | FastAPI + Uvicorn（Swagger UI） |
| 部署 | Docker（`pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime`）、docker compose（NVIDIA GPU） |
| 實驗比較用（不在主流程） | Mask2Former Swin-L、SAM ViT-H（HF transformers）、UniDepth v2（公制估計的對照組） |

## 3. 系統架構

![architecture](docs/architecture.png)

由左到右 5 步，每步的縮圖是 pipeline 對同一張 COCO 照片的實際輸出，下方標出對應的題號。各步驟的門檻、Mermaid 細節版與函式對應見 [docs/architecture.md](docs/architecture.md)。

## 4. 本地執行（不使用 Docker）

**系統需求**：Linux、NVIDIA GPU（顯示記憶體 ≥ 8 GB，實測約 5 GB；於 RTX 4090 驗證，推論約 135 ms/張）、CUDA 12.1 驅動、Python 3.11。**沒有 GPU 時程式會顯示錯誤並停止**，不支援 CPU 執行。

**步驟 1：取得程式碼**
```bash
git clone https://github.com/xup6YJ/eyecatch.git && cd eyecatch
```

**步驟 2：建立 Python 環境**
```bash
python3.11 -m venv env && source env/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# 公制估計（Depth Pro）：套件宣告 numpy<2，但在 numpy 2.4.6 下實測輸出逐位相同 → 以 --no-deps 安裝
pip install --no-deps "depth_pro @ https://github.com/apple/ml-depth-pro/archive/9e65e4dbe9568d23c546fcec53302b10445e109e.zip"
cp .env.example .env            # 可在 .env 修改帳號密碼等設定（見下方環境變數表）
```

**步驟 3：下載模型**（約 5 GB 到 `./models`，含 Depth Pro 1.9 GB；只需執行一次）
```bash
bash scripts/download_models.sh
```

**步驟 4：啟動服務**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
看到 `Application startup complete` 後開啟 <http://localhost:8000/>，以 `demo` / `eyecatch-demo` 登入。

**（選用）不開服務，直接批次處理一個資料夾** → 每隻 / 每對的 CSV 與標註圖：
```bash
python tools/run_folder.py samples/images outputs/demo
```
CSV 範例（含 mm 欄位）：`samples/csv/samples_per_animal_mm.csv`、`samples/csv/samples_pairs_mm.csv`。

### 重現完整實驗（需要 COCO）

```bash
# COCO 標註 + ≥2 隻貓的 id 清單 + 只下載需要的圖片（val 17 張、train 495 張）
SPECIES=cat bash scripts/prepare_coco.sh

# （選用）各動物類別分布統計
python tools/coco_animal_stats.py

# 主流程：512 張，含翻轉一致性驗證；可中斷續跑，有進度條
SPECIES=cat python pipeline.py --all
# 指定圖片：python pipeline.py 39769 263463

# 彙整（套用 configs/cat_exclusions.json 的人工排除）→ outputs/v3_cat/summary.txt
SPECIES=cat python tools/analyze_v3.py

# 最終測試：與人工盲標 GT 比較
SPECIES=cat python tools/make_annot_v3.py        # 產生盲標 HTML（outputs/annotate_cat_val.html）
SPECIES=cat python tools/eval_gt_v3.py data/gt/cat_val_eyes_gt.json
```

消融實驗腳本（實驗 A 需 Mask2Former，實驗 B 需 Animal-Pose test 影像）：
`tools/exp_a_animal_seg.py`、`tools/exp_a_bootstrap.py`、`tools/exp_b_eye_seg.py`、`tools/exp_b_stats.py`、`tools/gate_sweep.py`、`tools/cv_k_compare.py`、`tools/gate_cv_k_compare.py`、`tools/dedup_check.py`。各腳本開頭有用法說明。

### 環境變數（`.env.example`）

| 變數 | 預設 | 說明 |
|---|---|---|
| `SPECIES` | `cat` | 目標物種（COCO 類別名）；決定 YOLO 類別與眼睛 prompt 方框（貓 0.20、羊 0.10） |
| `REFINE` | `1` | 是否以 SAM 2.1 精修輪廓 |
| `FLIP` | `1` | 批次模式是否做翻轉一致性驗證 |
| `HF_HOME` / `HF_HUB_OFFLINE` | `./.cache/hf` / `1` | Hugging Face 快取 |
| `CUDA_VISIBLE_DEVICES` | `0` | 使用的 GPU |
| `API_USER` / `API_PASSWORD` / `API_KEY` | `demo` / `eyecatch-demo` / 空 | API 驗證 |
| `MAX_IMAGE_SIDE` | `2048` | 上傳影像長邊上限 |
| `METRIC` | `1` | 是否輸出 mm 估計值（Depth Pro）；`0` = 只輸出像素，也不下載 Depth Pro |
| `DEPTH_PRO_WEIGHTS` | `models/depth_pro.pt` | Depth Pro 權重位置 |

## 5. Docker 部署

映像只包含程式碼、腳本與 `samples/`（5 張範例圖與 CSV），**不含**資料集、模型權重或實驗輸出。模型放在主機的 `./models`（以 volume 掛載），容器**第一次啟動時自動下載**。

**啟動流程**（`scripts/docker-entrypoint.sh`）：
1. 檢查 GPU：沒有可用的 NVIDIA GPU → 顯示錯誤並停止（不會先下載模型）。
2. 檢查 `./models`：缺少任何模型 → 自動執行 `scripts/download_models.sh`（約 5 GB；`METRIC=0` 時不下載 Depth Pro）。
3. 載入模型並啟動 API（約 30 秒）。

**常用指令**

| 目的 | 指令 |
|---|---|
| 建置並啟動（前景，可看到下載與啟動訊息） | `docker compose up --build` |
| 背景啟動 | `docker compose up -d --build` |
| 查看紀錄 | `docker compose logs -f eyecatch-api` |
| 停止 | `docker compose down` |
| 修改設定（帳號密碼等） | `cp .env.example .env`，編輯後重新 `docker compose up` |

不使用 compose 的等效指令：
```bash
docker build -t eyecatch:v3 .
docker run --gpus all -p 8000:8000 -v $PWD/models:/app/models eyecatch:v3
# 有 .env 時加上 --env-file .env
```

**疑難排解**

| 訊息 | 原因與處理 |
|---|---|
| `錯誤：找不到可用的 NVIDIA GPU` | 主機沒有 GPU，或沒有用 `--gpus all` 啟動。本專案需要 CUDA GPU。 |
| `could not select device driver "nvidia" with capabilities: [[gpu]]` | 主機未安裝 NVIDIA Container Toolkit（Docker 本身的錯誤，發生在容器啟動前）。 |
| 開啟 <http://localhost:8000/> 無法連線 | 服務尚未啟動完成：第一次需等模型下載，之後約 30 秒；以 `docker compose logs -f` 確認出現 `Application startup complete`。 |
| 模型下載中斷 | 重新 `docker compose up` 即可，已下載完成的檔案會略過。 |

## 6. API 文件與測試帳號

啟動服務後（`uvicorn api.main:app --port 8000` 或 `docker compose up`，載入模型約 20–30 秒）：

### 6.1 網頁介面（一般使用者）：<http://localhost:8000/>

1. **登入頁**：頁面上直接顯示測試帳號。
2. 登入後進入**上傳頁**：選擇或拖曳照片 → 按「開始量測」。
3. 左邊顯示標註好的圖（輪廓、眼睛、雙眼距離、右眼連線），右邊用表格列出每隻的雙眼距離與每對的右眼距離（像素，另附「約 mm / 約 cm」估計欄）。

登入後會發一個 8 小時有效的 token（`TOKEN_TTL_SEC` 可調），之後的請求都用這個 token，瀏覽器不會記住密碼；關閉分頁或按「登出」即失效。

### 6.2 API（開發者）：<http://localhost:8000/docs>

- Swagger UI 頁首顯示測試帳號與使用步驟；按 **Authorize** 登入後即可在頁面上試用。
- **測試帳號**（HTTP Basic）：帳號 `demo`，密碼 `eyecatch-demo`（可在 `.env` 的 `API_USER` / `API_PASSWORD` 修改）。設定 `API_KEY` 後也可改用 header `X-API-Key`。

| 功能 | 方法與路徑 | 回傳 |
|---|---|---|
| ① 量測 | `POST /v1/measure`（欄位 `image`） | JSON；最上方 `摘要` 為可直接閱讀的結果，其餘為完整細節 |
| ② 視覺化 | `POST /v1/visualize`（欄位 `image`） | 標註好的 JPEG 圖片（在 /docs 頁面上會直接顯示） |
| 服務狀態 | `GET /health` | 不需登入 |

```bash
# ① 量測
curl -u demo:eyecatch-demo -F image=@samples/images/000000039769.jpg http://localhost:8000/v1/measure
# ② 視覺化（存成圖片）
curl -u demo:eyecatch-demo -F image=@samples/images/000000039769.jpg http://localhost:8000/v1/visualize -o result.jpg
```

`/v1/measure` 回應（節錄）：

```json
{
  "摘要": {
    "貓的數量": 2,
    "每隻雙眼距離_px": [{"編號": 0, "可量測": true, "質心": 19.8, "keypoint": 21.3},
                        {"編號": 1, "可量測": true, "質心": 26.1, "keypoint": 27.4}],
    "兩兩右眼距離_px": [{"配對": "#0 – #1", "兩隻皆可量測": true, "質心": 293.6, "keypoint": 294.3}],
    "每隻雙眼距離_mm": [{"編號": 0, "可量測": true, "質心": 26.9, "keypoint": 28.9},
                        {"編號": 1, "可量測": true, "質心": 27.7, "keypoint": 29.0}],
    "兩兩右眼距離_mm": [{"配對": "#0 – #1", "兩隻皆可量測": true, "質心": 414.2, "keypoint": 416.2}],
    "mm 說明": "mm 為 Depth Pro 單目深度估計值（不需相機參數）；雙眼距離單張約 ±13%，右眼距離另含兩隻的相對深度誤差（未直接驗證）。像素值為主要結果。"
  },
  "metric": {"model": "Depth Pro (apple/DepthPro, commit 9e65e4d)", "focal_px": 731.6, "hfov_deg": 47.2,
             "iod_mm_uncertainty": 0.13, "scale_uncertainty": 0.12},
  "animals": [{
    "id": 0, "det_score": 0.92, "box_xyxy": [12.2, 54.6, 317.9, 470.7], "mask_source": "sam2",
    "outline": [[[x, y], "..."]],
    "measurable": true,
    "gate_checks": {"eye_score": true, "nose_score": true, "resolution": true, "frontal": true, "eyes_in_own_mask": true},
    "eyes": {"right": {"keypoint": [268.4, 107.1], "centroid": [268.0, 106.6], "eye_box_xyxy": [265, 102, 272, 112], "outline": ["..."]},
             "left":  {"keypoint": [283.3, 122.2], "centroid": [282.1, 120.5], "eye_box_xyxy": [277, 116, 289, 126], "outline": ["..."]}},
    "IOD_px": {"kp": 21.25, "centroid": 19.81},
    "IOD_mm": {"kp": 28.90, "centroid": 26.87},
    "head_depth_m": {"kp": 0.995, "centroid": 0.992}
  }, "..."],
  "right_eye_pairs": [{"a": 0, "b": 1, "both_measurable": true, "RR_px": {"kp": 294.28, "centroid": 293.57},
                       "RR_mm": {"kp": 416.24, "centroid": 414.15}}]
}
```

- 左右為**動物自己的**左右；單位以像素為主；建議採用 `centroid`（最終測試中較準，見 §7.7）。
- `*_mm` 為**估計值**（Depth Pro；雙眼距離約 ±13%，R–R 誤差可能更大），驗證與限制見 [§7.10](#710-公制距離mm估計深度模型比較)、[§9](#9-已知限制)。完整回應範例：`samples/json/api_measure_39769.json`。
- `head_depth_m` = 貓頭到相機的估計距離（公尺）；`metric.focal_px` = 模型自估的焦距（像素）。
- `outline` 是簡化後的多邊形（`cv2.approxPolyDP`），不是完整 mask。
- `可量測` / `measurable` 為 false 的動物未通過可量測性閘門，**不應採用其量測值**。
- 進階參數：`/v1/measure?flip_check=true` 同時做水平翻轉一致性檢查（時間約 ×2）。

## 7. 消融實驗 (Ablation Study)

完整紀錄（含每一步的假設、觀察與否定的假說）見 [docs/ablation_log.md](docs/ablation_log.md)。以下為各主要模型的比較。

### 7.1 實驗 A：動物輪廓分割（偵測器 × SAM 2 精修）

資料為 COCO **val2017**，只評估目標類別。YOLO 與 Mask2Former 以 COCO train 訓練，所以分割一律只在 val 評估。

**羊（主要證據）**：47 張、GT 336 隻

| 設定 | AP | AP50 | AP75 | AP_S | AP_L | Boundary IoU | 黏連率 | ms/img |
|---|---|---|---|---|---|---|---|---|
| Mask2Former Swin-L | 0.446 | 0.767 | 0.466 | 0.154 | 0.681 | 0.680 | 9.8% | 56 |
| YOLO11x-seg | 0.535 | **0.832** | 0.602 | 0.270 | **0.730** | 0.722 | 4.4% | **16** |
| **YOLO11x → SAM 2.1** | **0.552** | 0.831 | **0.607** | **0.304** | 0.728 | **0.733** | **3.7%** | 115 |
| M2F → SAM 2.1 | 0.495 | 0.774 | 0.557 | 0.229 | 0.708 | 0.725 | 7.3% | 155 |

**貓（一致性佐證）**：17 張、GT 35 隻

| 設定 | AP | AP50 | AP75 | AP_S | AP_L | Boundary IoU | 黏連率 | ms/img |
|---|---|---|---|---|---|---|---|---|
| Mask2Former Swin-L | 0.651 | 0.970 | 0.688 | 0.252 | 0.722 | 0.571 | 8.8% | 56 |
| YOLO11x-seg | 0.696 | **0.999** | **0.784** | 0.550 | 0.718 | 0.618 | 6.7% | **22** |
| **YOLO11x → SAM 2.1** | **0.709** | 0.970 | 0.763 | **0.601** | **0.735** | **0.635** | **3.3%** | 111 |
| M2F → SAM 2.1 | 0.652 | 0.938 | 0.676 | 0.303 | 0.700 | 0.602 | 8.8% | 144 |

配對 bootstrap（以圖片為單位重抽 2000 次）的 ΔAP 與 95% CI：

| 比較 | 羊 | 貓 |
|---|---|---|
| YOLO − M2F | **+0.090** [+0.049, +0.124] | +0.045 [−0.043, +0.122] |
| YOLO+SAM2 − YOLO | +0.016 [+0.000, +0.030] | +0.013 [−0.034, +0.068] |
| YOLO+SAM2 − M2F+SAM2 | +0.056 [+0.021, +0.084] | +0.057 [+0.002, +0.116] |

偵測信心門檻（IoU 0.5 匹配的 precision / recall）：

| | conf ≥ 0.15 | **conf ≥ 0.25** | conf ≥ 0.35 | conf ≥ 0.5 |
|---|---|---|---|---|
| 貓 YOLO | .95 / 1.00 | **1.00 / .97** | 1.00 / .91 | 1.00 / .86 |
| 羊 YOLO | .72 / .84 | **.80 / .79** | .85 / .76 | .89 / .72 |

視覺比較（第一欄為 COCO GT；挑選方式為「模型間差異最大」的圖，不挑好看的，所以也包含 Mask2Former 較好的例子）：

![exp A cat](docs/figs/exp_a_compare_cat.jpg)
![exp A sheep](docs/figs/exp_a_compare_sheep.jpg)

**結論**：
- 偵測器採 **YOLO11x-seg**：羊上顯著較好，快 3.4×，黏連率減半。
- 輪廓精修用 **SAM 2.1（預設開啟、可關閉）**：增益集中在小目標與邊界。
- **SAM 2 無法修正錯誤的偵測框**：M2F 把兩隻黏在一起時，M2F→SAM2 仍然黏連。
- conf 用 ultralytics 預設的 0.25（不是在評估集上調出來的值）；0.5 會漏掉 14% 的貓。

### 7.2 姿態模型：ViTPose++ 人體 head vs AP-10K 動物 head

HF 上的 `usyd-community/vitpose-plus-huge` 只有 COCO 人體 head，`dataset_index` 0–4 輸出相同。AP-10K 動物 head 從 easy_ViTPose 轉換（`tools/convert_ap10k.py`），backbone 與前後處理相同，比較公平。

| 指標 | 人體 head | **AP-10K head** |
|---|---|---|
| COCO val 471 張：雙眼 kp 偵出率（score ≥ 0.3） | 77.0% | **85.9%** |
| COCO：閘門後翻轉 IOD 相對差中位 | 3.39% | **2.67%** |
| Animal-Pose 羊（GT）：keypoint NME | 0.126 | **0.094** |
| Animal-Pose 羊（GT）：**IOD bias** | **−19.5%** | +1.6% |
| Animal-Pose 羊（GT）：IOD MAPE | 19.7% | **6.2%** |

人體 head 會把眼點系統性地往臉中央偏。這種錯誤「穩定但有偏」：翻轉一致性看起來很好，只有 GT 才能揭露。→ 採 **AP-10K head**。

### 7.3 實驗 B：眼睛分割（SAM ViT-H vs SAM 2.1、prompt 方框大小）

資料為 Animal-Pose test（外部 GT，已檢查與 AP-10K 訓練集無重複）。以 GT bbox 輸入 pose，隔離偵測誤差。
- 眼睛 prompt = ViTPose 眼點（正點）+ 以眼點為中心、半邊長 `h·IOD_pred` 的方框。
- e = ‖p − g‖ / IOD_gt。

**原設定 h = 0.30 時，SAM 質心反而比 keypoint 差**（羊）：

| 方法 | mask 成功率 | NME | PCK@0.1 | IOD MAPE | BA ±1.96SD | mask 面積/IOD² |
|---|---|---|---|---|---|---|
| keypoint | 100% | **0.094** | **62.9%** | **6.2%** | **±13.4 px** | — |
| SAM-H multi | 96.9% | 0.126 | 45.2% | 12.7% | ±23.3 | 0.196 |
| SAM-H single | 91.4% | 0.112 | 53.8% | 11.8% | ±21.1 | 0.136 |
| SAM 2.1 multi | 98.4% | 0.125 | 39.3% | 10.9% | ±23.4 | 0.260 |
| SAM 2.1 single | 95.3% | 0.105 | 54.9% | 9.2% | ±23.8 | 0.218 |

原因：方框太大時，SAM 切到的是整個眼周區域（含眼眶毛、耳根），不是眼球。

**掃描方框大小，貓**（Animal-Pose test 貓 200 隻，雙眼可見 196）：

| h | 設定 | 成功率 | NME | PCK@0.1 | PCK@0.2 | IOD MAPE | BA ±1.96SD | mask 面積/IOD² |
|---|---|---|---|---|---|---|---|---|
| — | keypoint | 100% | 0.097 | 62.8% | 93.6% | 5.1% | ±4.5 | — |
| 0.10 | SAM 2.1 multi | 82.1% | 0.080 | 73.9% | 96.6% | 5.0% | ±4.5 | 0.054 |
| 0.15 | SAM 2.1 multi | 99.5% | 0.067 | 82.6% | 97.4% | 5.2% | ±5.2 | 0.093 |
| **0.20** | **SAM 2.1 multi** | **100%** | **0.061** | **88.0%** | 98.0% | 4.9% | ±5.0 | 0.129 |
| 0.20 | SAM 2.1 single | 99.0% | 0.062 | 86.3% | 99.0% | **4.6%** | ±4.7 | 0.121 |
| 0.25 | SAM 2.1 multi | 100% | 0.063 | 87.0% | 98.5% | 5.0% | ±6.4 | 0.147 |
| 0.30 | SAM 2.1 multi | 100% | 0.066 | 84.4% | 98.0% | 4.9% | ±4.9 | 0.172 |

羊的最佳值為 h = 0.10：SAM 2.1 multi 的 NME 0.069，keypoint 為 0.094。

統計檢定：

| | 羊 | 貓 |
|---|---|---|
| 2-fold CV ×50 held-out NME（SAM vs keypoint） | 0.073 vs 0.094 | **0.062 vs 0.097（−37%）** |
| CV 選中的設定 | sam2_multi@0.10（97/100 次） | sam2_multi@0.20（56 次）、samH_single@0.25（35 次） |
| 配對 bootstrap ΔNME（採用設定 vs kp） | −0.021 [−0.025, −0.017] | −0.037 [−0.042, −0.032] |
| Δ\|IOD 相對誤差\| | +0.003 [−0.002, +0.009]（不顯著） | −0.002 [−0.008, +0.004]（不顯著） |
| 眼睛分割耗時 | SAM-H 241 ms vs **SAM 2.1 83 ms** | — |

視覺比較（第一欄為 Animal-Pose GT；以固定亂數種子 0 抽 8 隻貓）：

![exp B cat](docs/figs/exp_b_eye_compare_cat.jpg)

**結論**：
- 眼睛分割採 **SAM 2.1-L multimask**，方框半邊長取物種先驗：**貓 0.20、羊 0.10**。最佳方框與眼睛相對大小成正比。
- 眼睛**位置**：SAM 質心顯著較準。
- 同一隻的 **IOD**：兩種定義無顯著差異。keypoint 兩眼的誤差高度相關，在相減時抵消。
- 跨動物的 **R–R**：兩隻動物的誤差不會抵消，取決於絕對定位誤差，所以以**質心為主要報告值**。

### 7.4 物種選擇：為什麼是貓

| Animal-Pose test，AP-10K | 羊 | 貓 |
|---|---|---|
| GT 雙眼可見 | 64% | **98%** |
| 閘門 precision / recall | 81.9% / 99.2% | **100% / 96.9%** |
| keypoint NME | 0.094 | 0.097 |
| keypoint IOD MAPE | 6.2% | **5.1%** |
| keypoint Bland–Altman ±1.96SD | ±13.4 px | **±4.5 px** |

貓的優勢不在「眼睛大所以定位準」：以 IOD 正規化後，兩者 NME 相同。真正的優勢在**正面率高**，被遮擋眼睛的幻覺較少。

### 7.5 可量測性閘門

| 版本 | 條件 | 效果 |
|---|---|---|
| 無閘門 | — | COCO 471 張：翻轉 IOD 差中位 9.5%，左右錯置約 39% |
| + 分數、解析度、正面度 ≥ 0.8 | 雙眼 kp ≥ 0.5、IOD ≥ 15 px、正面度 | 翻轉 IOD 差 **2.7%**，左右錯置 **6.3%** |
| + 鼻 kp ≥ 0.5 | | 羊：左右錯置 3.7% → 2.5% |
| 正面度 0.8 → **0.9** | 2-fold CV ×20：各折選 0.85 或 0.95（約各半），取中位數 0.90 | 羊：held-out precision 81.9% → 84.9%，recall 99.2% → 96.7%；0.85–0.95 間表現相同（§7.8） |
| + **雙眼在自身輪廓內**（v3） | 防止眼點落在另一隻臉上 | COCO 貓量測集觸發 65 隻 |

信心分數**不能**判斷可見性：Animal-Pose 中 GT 看不到的眼睛，**100%** 被給了 ≥0.5 的分數。

v3 在 COCO 貓量測集上，閘門通過者與未通過者的翻轉 IOD 相對差中位分別為 **2.9% 與 14.5%**。

### 7.6 v3 整體結果（COCO 貓量測集：val 17 + train 495 張）

| 項目 | 結果 |
|---|---|
| val 輪廓 | mask AP **0.714**（AP50 0.970），匹配 GT IoU 中位 0.897 |
| 通過閘門 | 457 / 1145 隻（39.9%） |
| R–R 配對 | **131 對**（人工排除拼貼 / 鏡像 / 畫作後；排除前 204 對） |
| IOD 中位（kp / centroid） | 30.2 / 30.9 px；兩定義差 −0.71 px，95% LoA [−4.38, +2.97] |
| 眼睛 mask 成功率 | 96.5%；質心與 kp 偏移中位 1.8 px |
| 翻轉一致性（通過者） | IOD 差中位 2.9%；左右錯置 kp 3.7% / centroid 2.2%；R–R 差中位 0.7–0.9% |
| 估計不確定度（由 Animal-Pose 貓 GT 換算） | R–R 1σ：centroid ±2.4 px、kp ±3.5 px；IOD MAPE 4.9% / 5.1% |
| 速度 | 135 ms/張（RTX 4090） |

測試資料 CSV 範例在 `samples/csv/`：

| 檔案 | 內容 |
|---|---|
| `v3_cat_per_animal_sample.csv` | 每隻：val 全部 + train 50 筆 |
| `v3_cat_pairs_sample.csv` | 每對 |
| `exp_a_*_summary.csv` | 實驗 A |
| `exp_b_prompt_sweep_*.csv` | 實驗 B 方框掃描 |

### 7.7 最終測試（COCO val 人工盲標，凍結後只評一次）

- 資料：COCO val2017 中 ≥2 隻貓的 **17 張、35 隻**（COCO GT 實例），由使用者以 `tools/make_annot_v3.py` 產生的工具**盲標**（整張圖 + 該貓放大圖，看不到任何模型預測）。標注檔：`samples/gt/cat_val_eyes_gt.json`。
- 重現：`SPECIES=cat python tools/eval_gt_v3.py samples/gt/cat_val_eyes_gt.json`（輸出 `samples/gt/final_test.txt`）。
- 凍結：`pipeline.py` sha256 `fd613bea767a`，評估時再次核對一致。CI = 以**圖片**為單位 bootstrap 2000 次。
- GT 組成：雙眼可見 18 隻、單眼可見 6、雙眼都看不到 5、臉看不到 6。

| 指標（通過閘門且 GT 雙眼可見，n=14 隻） | keypoint | SAM 2 質心 |
|---|---|---|
| NME **中位數** | 0.117 | **0.053** |
| NME 平均（含 1 隻身分錯置） | 0.534 | 0.484 |
| NME 平均（排除該隻） | 0.121 | **0.078** |
| PCK@0.1 / @0.2 | 35.7% / 82.1% | **67.9% / 85.7%** |
| 左右錯置 | 0% | 0% |
| IOD bias / MAPE [95% CI] | +3.8% / 6.7% [4.2, 10.1] | **+1.0% / 5.9%** [3.8, 8.5] |
| IOD Bland–Altman | +1.83 ± 5.59 px | **+0.24 ± 5.85 px** |
| **R–R**（兩隻皆通過閘門，n=4 對）MAPE [CI] | 1.88% [0.4, 4.0] | **0.99%** [0.2, 1.8] |
| R–R 絕對誤差中位 / BA | 3.3 px / +0.50 ± 10.65 px | **1.6 px** / +0.94 ± 6.87 px |

| 偵測與閘門 | 結果 |
|---|---|
| 偵測 | 34/35 隻；輪廓與 GT 的 IoU 中位 0.897 |
| 閘門（正類 = GT 雙眼可見） | 通過 19 隻：precision **73.7%**（14/19），recall **77.8%**（14/18） |
| 敏感度：排除凍結前看過的 3 張 | precision 86.7%、recall 76.5%；IOD MAPE kp 7.1% / 質心 6.4%；R–R 相同 |

![最終測試：人工 GT vs pipeline](docs/figs/final_test_gt_vs_pred.jpg)
*左欄：使用者盲標的 GT（黃 = 右眼、洋紅 = 左眼、黃線 = 兩兩右眼距離；"no eyes" = 標為看不到）；右欄：pipeline v3。前 4 列 = 全部 4 對可報告 R–R 的圖；後 2 列 = 失敗案例。*

**解讀與失敗分析**
1. **定位：SAM 2 質心優於 keypoint**，與開發集（Animal-Pose）的結論一致。COCO 上中位 NME 0.053 vs 0.117；Animal-Pose 上 0.062 vs 0.097。因此主報告值用質心。
2. **IOD 誤差約 6%（MAPE），R–R 約 1%**。R–R 的相對誤差小，是因為兩隻貓的距離（數百 px）遠大於單眼誤差（數 px）。不過只有 4 對，CI 很寬，不能做強結論。
3. **閘門誤放 5 隻，其中 4 隻是閉眼睡覺的貓**（39769 兩隻、187236、478393）。ViTPose 仍能定位閉著的眼瞼，分數也高，正面度條件擋不住。另 1 隻（49810 #0）臉轉開。開發集 Animal-Pose 的閘門 precision 是 100%，因為幾乎都是睜眼正臉的寵物照。**這是開發集與 COCO 之間的分布差異**，只有在 COCO 上人工標注才發現得到。
   - 定義問題：閉眼時「眼睛位置」仍可由眼瞼判斷。若把閉眼也算可量，precision 會更高，但這 4 隻沒有 GT 座標，無法計算。本報告採**嚴格定義**：標注者判斷看不到就算看不到。
4. **身分錯置 1 隻**（333772）：YOLO 把白貓和黑貓黏成一個偵測，眼睛點在黑貓上，輪廓卻配對到白貓。合併後的輪廓涵蓋兩隻，所以 `eyes_in_own_mask` 也擋不住。量到的 IOD 其實是黑貓的（29.1 vs GT 27.8 px），但歸屬錯誤。這是「多動物重疊 → 偵測合併」的已知弱點（實驗 A 的黏連率 3.3%）。
5. **改進方向**（未做，避免在測試集上調參）：
   - 加眼睛「睜開與否」分類，例如以 SAM 眼睛 mask 的長寬比或面積對 IOD² 比例判斷。
   - 對同一偵測框內出現第二張臉時拆分偵測。
   - 以上都需要新的開發資料來調，不能用這 17 張。

### 7.8 交叉驗證的 K：2-fold 夠嗎？

實驗 B 的設定選擇與閘門門檻都用重複 2-fold CV。這裡「訓練」只是從約 20 個候選中挑一個（沒有學習參數），約 100 隻就足以穩定估計每個候選的平均；2-fold 讓每折 held-out 最大、雜訊最小。為確認 K 不影響結論，以 4/5/10-fold 與 LOO 重跑（每次重複中每隻恰好當一次 held-out，合併計算；`tools/cv_k_compare.py`、`tools/gate_cv_k_compare.py`）：

| K | 眼睛設定選擇：貓 held-out NME | 羊 held-out NME | 閘門門檻：羊 held-out precision / recall | 貓 precision / recall |
|---|---|---|---|---|
| 2 | 0.0618 | 0.0731 | 84.9% / 96.5% | 99.3% / 100% |
| 4 | 0.0620 | 0.0730 | 84.7% / 96.2% | 99.4% / 100% |
| 5 | 0.0620 | 0.0730 | 85.0% / 95.6% | 99.4% / 100% |
| 10 | 0.0620 | 0.0730 | 84.6% / 95.3% | 99.5% / 100% |
| LOO | 0.0623 | 0.0730 | 85.9% / 95.3% | 99.5% / 100% |

- **held-out 表現與所選設定不隨 K 改變**；在全部資料上選並評估的樂觀偏差只有約 0.001 NME，挑選幾乎沒有過擬合。
- K 只影響選擇的穩定度：貓的 `sam2_multi@0.20` 與 `samH_single@0.25` 幾乎打平，被選中比例從 2-fold 的 51% 升到 LOO 的 98%，兩者 held-out 表現相同。
- 閘門：羊的各折選 0.85 或 0.95（幾乎打平），pipeline 的 0.90 是中位數。貓沿用羊的門檻；貓自己的最佳值是 0.70，但在 Animal-Pose 貓上兩者只差 196 隻中的 2 隻（recall 99.0% vs 100%）。

### 7.10 公制距離（mm）估計：深度模型比較

完整方法、事前登記的判定準則與原始數據：[docs/metric_distance.md](docs/metric_distance.md)。腳本：`tools/metric_depth_infer.py`、`tools/metric_distance_eval.py`、`tools/human_ipd_select.py`、`tools/human_ipd_eval.py`、`tools/make_depth_compare_fig.py`。

<p align="center"><img src="samples/vis/val2017_551815_mm.jpg" width="60%"></p>

**問題**：單張照片沒有尺度。換算成公尺需要深度 Z 與焦距 f。
- 抽查 COCO 400 張、Open Images 500 張，**有 EXIF 焦距的都是 0 張**，所以焦距也必須估計。
- 找不到「真實的貓 + 公制深度」的公開資料集：CoP3D 只有 SfM 相對尺度；RGBD-Dog 需申請；DogMo 未公開；WildRGB-D、Ego-Exo4D 沒有貓；EgoPet 的相機綁在貓身上，拍不到牠自己的臉。

**換算方法**（兩個模型共用；公式見 [§8.2](#82-量測方法與公式)）：
- 雙眼共用一個**頭部深度**：取雙眼中點、半徑 0.5·IOD 的圓與該隻輪廓的交集，取深度中位數。
- IOD_mm = IOD_px · Z / f；R–R 以兩隻各自的頭部深度反投影成 3D 再算距離。
- 實作在 `metric.py`，疊加在 pixel 量測之上；**不修改凍結的 `pipeline.py`**（sha256 仍為 `fd613bea767a`）。

#### 候選模型

兩者都能從單張照片**同時估計度量深度與焦距**；不需要焦距的模型（例如 Metric3D v2）因為 COCO 沒有 EXIF 而不列入。

| 模型 | 架構 | 權重 | 授權 | 推論時間* |
|---|---|---|---|---|
| **Depth Pro**（Apple, 2024） | 多尺度 ViT（DINOv2 ViT-L）+ 焦距估計頭 | `apple/DepthPro`，1.9 GB | 權重 apple-amlr（研究用） | 約 171 ms |
| **UniDepth v2**（ETH, 2025） | ViT-L/14 + 相機射線模組 | `lpiccinelli/unidepth-v2-vitl14`，1.4 GB | CC BY-NC 4.0 | 約 31–64 ms |

\* RTX 4090，兩個模型同時在同一張 GPU 上執行，只供參考。

#### 檢驗設計（判定準則在看結果前登記）

貓沒有公制 GT，所以分成兩層，各回答一個問題：

| 檢驗 | 資料 | 回答的問題 | 通過條件 |
|---|---|---|---|
| **T1 相對深度** | COCO train 同一張圖的兩隻可量測貓（112 對） | 深度模型能否修正遠近造成的大小差異？同一張圖焦距相同，所以**與 f 無關** | log(IOD_px 比) 對 log(Z 比) 的斜率在 [−1.3, −0.7]，且換算後兩貓差異縮小 |
| **T2 跨圖離散度** | COCO train 可量測貓（414 隻） | 換算後各隻貓的 IOD_mm 是否集中？ | 越集中越好（輔助指標） |
| **人類瞳距當尺** | COCO train **人工標注的人眼**（固定種子抽 600 張圖、693 張正面人臉） | 深度 × 焦距的**絕對尺度**對不對？ | 最正面四分位的中位數在 63 mm ±10% |

- 只用 train2017；val2017 是 pixel 量測的凍結測試集，**不參與選擇**，最後只做描述。
- 人類成人瞳距平均約 63 mm，大多數在 50–75 mm（Dodgson 2004）。人眼位置用 COCO 人工標注，不經過我們的姿態模型，所以誤差只來自深度與焦距。
- 模型選擇規則：依序看 T1 斜率最接近 −1 → T2 離散度較小；兩者矛盾時交由人工討論。

#### 結果 1：焦距估計（512 張貓圖）

| | Depth Pro | UniDepth v2 |
|---|---|---|
| 水平視角中位（5–95%） | 42.7°（16.1–61.8°） | 49.1°（23.9–65.3°） |
| 兩模型焦距比 f_DP / f_UD | 中位 ×1.14；**35% 的影像相差超過 25%** | |

焦距等比例影響 mm（IOD_mm ∝ Z / f），而且兩個模型對 Z 和 f 的估計是**相關的**（log Z 差與 log f 差的相關係數 +0.59）。

#### 結果 2：T1 相對深度（centroid，112 對）—— 兩個模型都通過

| 模型 | 斜率（理想 −1） | median\|log 比\|：px → mm | mm 比 px 更接近 1 | 通過 |
|---|---|---|---|---|
| Depth Pro | **−1.03** [−1.18, −0.85] | 0.233 → 0.167 | 65% | ✅ |
| UniDepth v2 | −0.91 [−1.06, −0.74] | 0.233 → **0.148** | 63% | ✅ |

- 敏感度：頭部深度取樣半徑 r = 0.3 / 0.5 / 1.0·IOD 的斜率差 ≤ 0.01；keypoint 版（125 對）結論相同（Depth Pro −1.11、UniDepth −1.00）。
- 斜率的 95% CI 為 bootstrap 2000 次。

#### 結果 3：T2 絕對尺度（centroid，414 隻）—— 兩個模型差 1.5 倍

| | IOD_mm 中位（5–95%） | log 穩健 SD |
|---|---|---|
| pixel（參考） | — | 0.482 |
| **Depth Pro** | **38.1 mm**（26.3–54.9） | **0.197** |
| UniDepth v2 | 55.4 mm（34.9–113.0） | 0.310 |
| 陷阱示範：Depth Pro 左右眼各自取深度 | 42.6 mm | 0.220 |

- 兩模型 log(IOD_mm) 的 Bland–Altman：平均 −0.41（UniDepth 是 Depth Pro 的 1.5 倍），95% LoA ±0.63。
  拆解：UniDepth 的 Z 大約多 22%、f 大約少 22%，**兩項往同一個方向疊加**。
- **陷阱示範**：左右眼各自取深度時，兩眼深度差中位數有 10.7 mm（眼距本身才約 38 mm），IOD 被高估約 12%、離散度變大 → 證實「雙眼共用頭部深度」的設計。
- R–R_mm 中位數：Depth Pro 364 mm、UniDepth 535 mm。兩隻貓的深度差中位數 17–23 cm，影像平面距離不等於實際距離，所以 3D 反投影是必要的。
- **到這一步還無法判斷哪個模型對**：T1 兩個都通過；T2 Depth Pro 較集中，但「集中」也可能只是模型偏好某個大小。所以加做人類瞳距當尺。

#### 結果 4：人類瞳距當尺（693 張人臉）—— 決定性的檢驗

| 正面度四分位 | Depth Pro IPD 中位 | UniDepth v2 IPD 中位 |
|---|---|---|
| Q1 | 61.4 mm（×0.97） | 67.5 mm（×1.07） |
| Q2 | 61.4 mm（×0.97） | 70.4 mm（×1.12） |
| Q3 | 62.7 mm（×0.99） | 72.0 mm（×1.14） |
| **Q4（最正面，主要指標）** | **60.9 mm**（95% CI 59.6–62.3）**×0.97 ✅** | 71.7 mm（67.7–76.6）×1.14 ❌ |
| 單張尺度誤差（扣除生物變異 0.06） | **±12%** | ±28% |
| 全部 5–95% | 40.9–72.9 mm | 50.3–222.3 mm |

- UniDepth 對 Depth Pro 的比例：人臉上 ×0.74、貓上 ×0.67，**方向一致** → UniDepth 系統性高估尺度，這解釋了貓上 1.5 倍的差距。
- 中位數略低於 63 mm，可能的原因之一是 COCO 裡有**兒童**（瞳距較小），見下方比較圖的第 2、4 列。
- 貓圖中同時有正面人臉的只有 9 張臉（同場景），n 太小只描述：Depth Pro 中位 56.2 mm、UniDepth 64.2 mm（另有 125、163 mm 的離群值）。

#### 視覺比較

**人臉（絕對尺度）**：第一欄為 **GT**（COCO 人工標注的眼睛位置，文獻瞳距約 63 mm）；固定種子 0 從最正面四分位隨機抽 4 張，不挑好看的。深度以 1/Z 顯示（亮 = 近），同一列兩個模型共用色階。

![depth compare human](docs/figs/depth_compare_human.jpg)

**貓**：貓**沒有深度 GT**，第一欄放原圖與 pixel 量測；固定種子 0 從有 ≥2 隻可量測貓的圖中隨機抽 4 張。點 = 右眼。

![depth compare cat](docs/figs/depth_compare_cat.jpg)

- 第 2 列（308739）：兩個模型的焦距差 **4 倍**（2619 vs 626 px），估出的距離約 5 m 對約 1.8 m，眼距 35–41 mm 對 56–59 mm。這是「焦距是主要不確定來源」的典型例子。
- 第 4 列是兩隻小貓：兩個模型都給出 25–37 mm，彼此一致，也符合小貓的體型。
- 相對深度兩個模型都很合理（遠近關係、輪廓邊緣），差異主要在**整體尺度**。

#### 結論

- **採用 Depth Pro**：T1 斜率最接近 −1、T2 較集中，而且人類瞳距檢驗通過（偏差 3%、單張 ±12%）。UniDepth 系統性高估尺度約 14%，未通過。
- **不做校正**（使用者決定）：人臉上的 ×0.97 未套用。
- ⚠️ 貓的 mm 是 Depth Pro **直接從貓的照片**算出來的；人臉**只用來檢查 Depth Pro 這把尺準不準**，沒有任何人臉數據被拿來換算貓。「×0.97」是 693 張人臉的整體系統偏差，不是單張照片的誤差。
- **貓 IOD_mm 的不確定度**粗估為 √(12%² + 6%²) ≈ **±13%**：尺度誤差加上 pixel IOD 誤差（[§7.7](#77-最終測試coco-val-人工盲標凍結後只評一次) MAPE 約 6%）。R–R_mm 另含兩隻貓的相對深度誤差，**未直接驗證**。
- val2017（凍結測試集，只描述，18 隻、6 對）：Depth Pro 貓 IOD_mm 中位 35.8 mm、UniDepth 51.2 mm，規律與 train 相同。
- 實作一致性：API 的輸出與驗證實驗在 15 張圖、75 個值上**逐位相同**；Depth Pro 在 numpy 1 / 2 下的輸出也逐位相同。
- 限制（沒有貓的公制 GT、可能的物體大小先驗等）見 [§9](#9-已知限制) 第 7 點。

## 8. 構思整理

較完整的版本見 [docs/design_notes.md](docs/design_notes.md)，包含所有公式。

### 8.1 決策脈絡

1. **先找出真正難的地方**：COCO 沒有動物眼睛的標註。分割可以用 COCO GT 評估，但「眼睛位置」與「距離」沒有現成 GT，所以驗證設計是本題的核心。
2. **第一個 bug 帶來的教訓**：初版把「左眼」取成鼻子（keypoint 索引錯）。之後每一步都先做 sanity check（翻轉一致性、目視），不只看數字是否合理。
3. **姿態模型**：發現 HF 版 ViTPose++ 只有人體 head，於是自行轉換 AP-10K 動物 head，兩者並跑比較。人體 head 的 IOD 低估 19.5%，這是只有 GT 才看得出的「穩定但有偏」。
4. **眼睛中心兩種定義並報**：keypoint 與 SAM 眼睛 mask 質心，同一量絕不混用。後續實驗證明兩者各有優勢：IOD 等價，R–R 質心較準。
5. **閘門**：發現模型對看不到的眼睛仍給高分（100% 幻覺），所以分數不能當可見性，改用幾何條件。正面度門檻以交叉驗證選出。
6. **物種**：先以全物種的可量測率選了羊。後來討論「貓眼睛較大是否較好抓」，用外部 GT 實測後發現答案是「不是因為眼睛大，而是因為正面率高」，於是改以貓為主、羊為對照。
7. **外部 GT**：翻轉一致性只證明精密度，不證明準確度。採用 Animal-Pose，並用 pHash + dHash 檢查與 AP-10K 訓練集沒有重複。
8. **實驗 A / B**：
   - 用配對 bootstrap 與交叉驗證做決策，不只比平均值。
   - 有些假設被實驗否定，例如「SAM 2 會把相鄰的羊黏在一起」，實際上黏連率反而下降。
   - 原本 0.30 的方框太大；最佳方框大小與物種有關。
9. **整合時的失敗案例**：一隻貓在圓形鏡框前。SAM 2 分割出了鏡框，ViTPose 把前景貓的眼睛點到後面那隻臉上，產生 R–R = 2.6 px 的假量測。為此加了兩個防護：精修一致性檢查、眼睛須在自身輪廓內。
10. **人工排除**：拼貼、鏡子倒影、畫作上的貓，R–R 沒有物理意義，而且所有自動檢查都會通過，只能人工排除（21 張）。
11. **驗證流程**：量測參數在 Animal-Pose（開發集）上以交叉驗證選定；pipeline 凍結後，在人工盲標的 COCO val 上做一次性最終測試。
    - **名詞釐清**：Animal-Pose 的 "test" split 在本專案中是**開發 / 驗證集**（我們在上面選參數），不是測試集。真正的測試集只有 COCO val 人工盲標。
    - 在 Animal-Pose 上以 2-fold CV 選定的量測參數：
      - 姿態模型：AP-10K 動物 head（人體 head IOD bias −19.5%，AP-10K +1.6%）。
      - 眼睛分割：SAM 2.1 multimask，方框半邊長貓 0.20·IOD（held-out NME 質心 0.062 vs keypoint 0.097）。
      - 閘門正面度門檻：0.90。
    - **不是每個元件都由 Animal-Pose 決定**：
      - keypoint 與質心：Animal-Pose 上 IOD 兩者無顯著差異，只有 R–R 質心較佳（σ_RR −16%）→ 兩者並報、質心為主要報告值。
      - 輪廓模型（YOLO11x-seg + SAM 2.1）：由實驗 A 以 COCO GT mask 決定。
      - 兩個防護（精修一致性、眼睛須在自身輪廓內）：來自 COCO 冒煙測試的失敗案例；門檻為事前設定的保守值，未在 GT 上調整。其中 1 張（63552）屬於 val，已揭露並做排除敏感度分析。
      - 拼貼 / 鏡像 / 畫作：人工排除。
    - 調整完後**凍結 pipeline**（記錄 sha256），再由人工盲標 COCO val 17 張 / 35 隻作為最終測試，只評一次。COCO test2017 的標註不公開，所以以 val 作為測試集。
    - 最終測試確認了開發集的結論（質心優於 keypoint：NME 中位 0.053 vs 0.117），也發現開發集看不到的問題（閉眼的貓、偵測合併）。
12. **視覺化比較**：第一欄一律放 Ground Truth。挑圖用「模型間差異最大」或固定亂數種子，不挑好看的。
13. **公制距離（mm）**：pixel 之外，使用者想知道真正的距離。
    - COCO 沒有 EXIF 焦距，也沒有「真貓 + 公制深度」的公開資料，所以改用能同時估深度與焦距的單目模型。
    - 兩個候選模型在貓上都通過同圖一致性，但絕對尺度差 1.5 倍 → 一致性只能證明**相對**尺度。
    - 無法申請狗的 RGB-D 資料、也無法實拍貓 → 改用 COCO **人工標注的人眼瞳距**（文獻約 63 mm）當尺。這一步決定採用 Depth Pro。
    - 自我更正：人臉檢驗原本被描述為「不受循環性影響」，但模型同樣可能靠人臉的典型大小推深度。比較精確的說法是：它證明了模型的公制尺度在 COCO 類照片中已校準。

### 8.2 量測方法與公式

- 眼睛中心：
  - `kp` = ViTPose keypoint
  - `centroid` = (1/|M|) Σ_{(x,y)∈M} (x, y)，M 為 SAM 2 眼睛 mask
- **雙眼距離** IOD_i = ‖L_i − R_i‖₂
- **右眼距離** R–R_ij = ‖R_i − R_j‖₂（同圖所有 i < j 的配對，兩隻皆須通過閘門）
- **正面度** = IOD / mean(‖L − N‖, ‖R − N‖)，N 為鼻點
- **誤差傳播**：兩隻動物的誤差獨立時，σ_RR ≈ √2 · σ_1D
- **公制估計**（Depth Pro 估深度圖 D 與焦距 f；c = 影像中心）：
  - 頭部深度 Z_i = median{ D(x, y) : ‖(x, y) − (L_i + R_i)/2‖ ≤ 0.5·IOD_i，(x, y) ∈ 輪廓_i }
  - IOD_mm = IOD_px · Z_i / f
  - 反投影 P = ((u − c_x)·Z/f, (v − c_y)·Z/f, Z)；R–R_mm = ‖P(R_i, Z_i) − P(R_j, Z_j)‖₂
  - 不確定度：σ_rel(IOD_mm) ≈ √(σ_scale² + σ_px²) ≈ √(0.12² + 0.06²) ≈ 0.13

### 8.3 評估指標公式

| 指標 | 公式 |
|---|---|
| mask IoU | \|P ∩ G\| / \|P ∪ G\| |
| COCO mask AP | IoU 門檻 0.50:0.05:0.95，各門檻 101 點插值 PR 曲線面積的平均（pycocotools） |
| Boundary IoU | 只在輪廓附近 d = 2% 影像對角線的邊界帶內計算 IoU |
| 黏連率 | 預測 mask 同時覆蓋 ≥2 隻 GT 動物、各 >20% 面積的比例 |
| NME | mean(‖p − g‖₂ / IOD_gt) |
| PCK@t | mean(‖p − g‖₂ / IOD_gt ≤ t)，t = 0.1、0.2 |
| IOD bias / MAPE | mean(r) / mean(\|r\|)，r = (IOD_pred − IOD_gt) / IOD_gt |
| Bland–Altman | mean(d) ± 1.96·SD(d)，d = pred − GT（px） |
| 閘門 precision / recall | 正類 = GT 雙眼可見 |
| 信賴區間 | 以圖片（或動物）為單位的配對 bootstrap，2000 次，取 2.5 / 97.5 百分位 |
| 選參 | 2-fold CV 重複 50 次：一半選參、另一半報告 |

### 8.4 驗證方法

| 層次 | 資料 | 回答的問題 |
|---|---|---|
| 開發集 | Animal-Pose 的 test split 貓 200 隻（外部 GT、無洩漏；本專案作為開發集，非測試集） | 準確度、選參數（CV） |
| 精密度 | COCO 量測集的水平翻轉 | IOD 不變、L/R 互換是否正確；只驗證，不篩選 |
| 輪廓準確度 | COCO val GT mask | mask AP、IoU |
| 最終測試 | COCO val 人工盲標（凍結後只評一次） | COCO 情境、多隻貓 R–R 的真實準確度 |
| 公制：相對深度 | COCO train 同圖兩貓（112 對） | 深度模型能否修正遠近造成的大小差異（與焦距無關） |
| 公制：絕對尺度 | COCO train 人工標注的人眼（693 張臉；文獻瞳距約 63 mm） | 深度 × 焦距的尺度偏差與單張誤差 |

## 9. 已知限制

1. **拼貼圖、鏡像、畫作**：COCO 的 cat 標註不保證是同一場景的真實動物。拼貼 11 張、鏡子或倒影 6 張只排除 R–R；畫作或印刷品 4 張整張排除。這些是**人工排除**的（清單在 `configs/cat_exclusions.json`）。這些圖全部通過閘門與翻轉檢查，目前 pipeline 無法自動辨識。對新影像使用 API 時，使用者需自行確認。
2. 凍結前曾看過 3 張 val 圖（39769、49810、63552）；最終測試已另報排除這 3 張的敏感度分析（§7.7），結論不變。
3. 人工 GT 只由一人標一次，無法估計標注者本身的誤差。
4. val 樣本小（17 張 / 35 隻；兩隻皆通過閘門的 R–R 只有 **4 對**），R–R 的最終測試信賴區間很寬，只能當佐證。
5. **閉眼**：閘門無法辨識閉眼睡覺的貓（最終測試的 5 隻誤放中有 4 隻是閉眼）。開發集 Animal-Pose 幾乎都是睜眼正臉，所以開發時沒有發現。
6. **偵測合併 → 身分錯置**：兩隻重疊的貓被 YOLO 合成一個偵測時，眼睛可能被算給錯的那隻（最終測試 1/14）。
7. **mm 是估計值，沒有用貓的公制 GT 直接驗證**（[§7.10](#710-公制距離mm估計深度模型比較)）：
   - 沒有相機參數（COCO 已移除 EXIF），深度與焦距都由 Depth Pro 從單張照片估計。雙眼距離單張約 ±13%；R–R 另含兩隻的相對深度誤差，誤差可能更大且未直接驗證。
   - 絕對尺度是用**人類瞳距**驗證的（偏差 3%、單張 ±12%），不是用貓。對貓同樣準確，是建立在「同類場景、同一模型」與同圖相對深度一致的間接證據上。
   - 單目深度模型可能利用物體的典型大小推深度。異常大小的貓（幼貓、大型品種）或玩偶、雕像，mm 可能被推向「一般貓」的大小。
   - 找不到貓雙眼距離的文獻參考值，所以無法做生理合理性的硬性檢查。
   - 不做校正（人臉上的 ×0.97 未套用）。**像素值仍是主要結果**；需要精確公分值時，應在照片中放入已知尺寸的參照物或使用已校正的相機。
   - Depth Pro 權重採 Apple 研究授權（apple-amlr），僅限研究用途（見 [§11](#11-授權與資料來源)）。
8. 3/4 側臉：正面度單一指標的分辨力有限。
9. 眼睛 prompt 方框為物種先驗（貓 0.20、羊 0.10），換物種需重新調整。

## 10. 專案結構

```
├── pipeline.py              # 主流程 v3（已凍結）
├── metric.py                # 公制估計（Depth Pro；疊加在 pixel 量測上）
├── pipeline_v2.py           # 舊版（§1–§5 實驗使用）
├── api/main.py              # FastAPI
├── tools/
│   ├── run_folder.py        # 任意資料夾推論 → CSV + 視覺化
│   ├── analyze_v3.py        # v3 彙整
│   ├── make_annot_v3.py     # 盲標 HTML
│   ├── eval_gt_v3.py        # 最終測試評估
│   ├── make_ids.py, download_coco_images.py, coco_animal_stats.py
│   ├── convert_ap10k.py     # AP-10K head 轉 transformers
│   ├── exp_a_*.py, exp_b_*.py, gate_sweep.py, cv_k_compare.py, gate_cv_k_compare.py, dedup_check.py
│   ├── make_arch_fig.py, make_comparison_figs.py, make_eye_compare_fig.py
│   ├── metric_depth_infer.py, metric_distance_eval.py   # 公制：深度推論、貓一致性檢驗
│   ├── human_ipd_select.py, human_ipd_eval.py           # 公制：人類瞳距當尺
│   └── make_depth_compare_fig.py                        # 公制：深度模型比較圖
├── scripts/                 # download_models.sh、prepare_coco.sh
├── configs/cat_exclusions.json
├── samples/                 # 範例圖（images/，含 SOURCES.csv）、視覺化（vis/）、CSV（csv/）
├── docs/                    # architecture.{md,png}、design_notes.md、ablation_log.md、metric_distance.md、figs/
├── Dockerfile, docker-compose.yml, .dockerignore
├── requirements.txt, .env.example
```

## 11. 授權與資料來源

- **YOLO11 / ultralytics 為 AGPL-3.0**。本專案（含 API 服務）若公開部署，需以 AGPL 相容方式提供原始碼。
- SAM 2：Apache-2.0。ViTPose：Apache-2.0。AP-10K head 權重來自 easy_ViTPose。
- **Depth Pro**：程式碼為 Apple Sample Code License；權重（HF `apple/DepthPro`）為 **apple-amlr 研究授權，限研究用途**。不需要 mm 時可設 `METRIC=0`，不會下載也不會載入。
- UniDepth v2（只用於 §7.10 的比較實驗，不在主流程）：CC BY-NC 4.0。
- 人類瞳距參考值：Dodgson, N. A. (2004). *Variation and extrema of human interpupillary distance*. Proc. SPIE 5291。
- `samples/images/` 的 5 張圖來自 COCO val2017（Flickr，各圖授權見 `samples/images/SOURCES.csv`）。
- 外部 GT：Animal-Pose（Cao et al., ICCV 2019）。不隨本 repo 散佈。
