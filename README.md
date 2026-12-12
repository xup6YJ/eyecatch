# EyeCatch — COCO 多隻貓的輪廓 / 眼睛分割與雙眼距離量測

GitHub：<https://github.com/xup6YJ/eyecatch>

## 快速開始（3 步驟）

> 需求：Linux、**NVIDIA GPU**（顯示記憶體 ≥ 8 GB；實測約 5 GB）、Docker 與 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)、約 12 GB 磁碟空間（映像 7.3 GB + 模型 3 GB）。

```bash
git clone https://github.com/xup6YJ/eyecatch.git && cd eyecatch
docker compose up --build
```

看到 `Application startup complete` 後，用瀏覽器開啟 **<http://localhost:8000/>**，以測試帳號登入：

| 帳號 | 密碼 |
|---|---|
| `demo` | `eyecatch-demo` |

- 第一次啟動會**自動下載模型**（約 3 GB 到 `./models`，需數分鐘），之後啟動不會再下載。
- 沒有 GPU 時會直接顯示錯誤並停止（見 [§5 疑難排解](#5-docker-部署)）。
- API 文件：<http://localhost:8000/docs>；可用 `samples/images/` 的圖片測試。

## 1. 專案介紹

這個專案把影像分割模型的輸出用在**量測**（metrology）上：

1. 從 COCO 2017 挑出有 **≥2 隻同種動物** 的圖片。本專案選**貓**（羊作為對照物種，理由見 [§7.4](#74-物種選擇為什麼是貓)）。
2. 用分割模型框出每隻動物的**輪廓**與**眼睛**。
3. 量測每隻動物的**雙眼距離**（IOD，inter-ocular distance）。
4. 量測任兩隻動物的**右眼距離**（R–R）。
5. 說明使用的模型、選擇理由與評估公式（[§7 消融實驗](#7-消融實驗-ablation-study)）。
6. 說明量測方式、公式與驗證方法（[§8 構思整理](#8-構思整理)）。

量測慣例：
- 單位為像素。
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
| 資料與評估 | pycocotools、NumPy、SciPy（匈牙利配對）、pandas |
| API | FastAPI + Uvicorn（Swagger UI） |
| 部署 | Docker（`pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime`）、docker compose（NVIDIA GPU） |
| 實驗比較用（不在主流程） | Mask2Former Swin-L、SAM ViT-H（HF transformers） |

## 3. 系統架構

![architecture](docs/architecture.png)

由左到右 5 步，每步的縮圖是 pipeline 對同一張 COCO 照片的實際輸出，下方標出對應的題號。各步驟的門檻、Mermaid 細節版與函式對應見 [docs/architecture.md](docs/architecture.md)。

### 3.1 各步驟與參數

目前預設版本為 **v3.1**（= v3 + 最小雙眼距離 20 px + 可信度標記，見 [§7.10](#710-參數依據文獻與分組分析)）。每個參數作用在哪一步、值是多少、怎麼決定的：

```
影像
 │
 ① 偵測：YOLO11x-seg 找出每隻貓的框
 │     └ 偵測信心 ≥ 0.25                              → 分數太低的框丟掉
 │
 ② 輪廓：SAM 2.1 以框為提示畫出貓的輪廓                [題 2：動物輪廓]
 │     └ 精修一致性：與 YOLO mask 的 IoU ≥ 0.5         → 否則退回 YOLO 的 mask（防止分割到別的物體）
 │
 ③ 找眼睛：ViTPose++-H（AP-10K 動物 head）在框內點出左眼、右眼、鼻子
 │
 ④ 閘門：這隻貓能不能量？（全部通過才標為「可量測」）
 │     ├ 眼睛分數 ≥ 0.5、鼻子分數 ≥ 0.5
 │     ├ 雙眼距離 ≥ 20 px                              → 臉太小不量（量測下限）
 │     ├ 正面度 = 雙眼距離 ÷ 平均眼鼻距離 ≥ 0.9         → 側臉不量
 │     └ 雙眼在自己的輪廓內（容許 0.15 × 雙眼距離）     → 防止眼睛點到另一隻貓
 │
 ⑤ 眼睛輪廓：SAM 2.1 在每隻眼睛周圍畫出眼睛 mask       [題 2：眼睛]
 │     ├ 提示 = 眼睛 keypoint + 方框（半邊長 0.20 × 雙眼距離）
 │     └ 3 個候選中取「含 keypoint、面積 ≤ 1.2 × 方框」且分數最高者
 │
 ⑥ 量測：眼睛中心 = 眼睛 mask 的質心（keypoint 並列報告）
       ├ 每隻：雙眼距離 IOD = ‖左眼 − 右眼‖              [題 3]
       ├ 每兩隻：右眼距離 R–R = ‖右眼ᵢ − 右眼ⱼ‖           [題 4]
       └ 可信度：雙眼距離 ≥ 30 px「高」、20–30 px「中」   → 每個量測值附上可信度（配對取兩隻中較低者）
```

| 步驟 | 參數 | 值 | 怎麼決定的 |
|---|---|---|---|
| ①② | 偵測器 + 精修 | YOLO11x-seg + SAM 2.1 | 依貓大小分組比較，COCO 大小範圍內與 Mask2Former + SAM 2.1 打平，黏連率低、較快（[§7.1](#71-實驗-a動物輪廓分割偵測器--sam-2-精修)） |
| ① | 偵測信心 | 0.25 | 貓的外部開發集 F1 平台內（[§7.1](#71-實驗-a動物輪廓分割偵測器--sam-2-精修)、[§7.9](#79-全參數系統化檢查)） |
| ② | 精修一致性 IoU | 0.5 | 貓與羊的 mask AP 平台內（[§7.9](#79-全參數系統化檢查)） |
| ③ | 姿態模型 | AP-10K 動物 head | 人體 head 低估雙眼距離 19.5%（[§7.2](#72-姿態模型vitpose-人體-head-vs-ap-10k-動物-head)） |
| ④ | 眼 / 鼻分數 | 0.5 / 0.5 | COCO train 翻轉一致性：0.5 是穩定與不穩定的分界（[§7.9](#79-全參數系統化檢查)） |
| ④ | 最小雙眼距離 | **20 px** | 文獻只給大方向；COCO train 依雙眼距離分組的翻轉一致性：< 20 px 左右錯置 9–15%，≥ 20 px 降到約 2%（[§7.10](#710-參數依據文獻與分組分析)） |
| ④ | 正面度 | 0.9 | Animal-Pose GT 交叉驗證（[§7.5](#75-可量測性閘門)、[§7.8](#78-交叉驗證的-k2-fold-夠嗎)） |
| ④ | 輪廓內容許半徑 | 0.15 × 雙眼距離 | 冒煙測試的失敗案例後加入的保守值。文獻（COCO / AP-10K 的 OKS）換算為 0.28；改用 0.28–0.32 只影響 COCO train 3/459 隻、val 0 隻，維持 0.15（[§7.10](#710-參數依據文獻與分組分析)） |
| ⑤ | 眼睛提示方框 | 0.20 × 雙眼距離 | Animal-Pose 貓交叉驗證（[§7.3](#73-實驗-b眼睛分割sam-vit-h-vs-sam-21prompt-方框大小)） |
| ⑤ | mask 面積上限 | 1.2 × 方框 | 與 SAM 論文的標準選法（取預測分數最高、不設上限）在貓與羊上皆無顯著差異，維持（[§7.10](#710-參數依據文獻與分組分析)） |
| ⑥ | 眼睛中心 | mask 質心 | 開發集與最終測試都比 keypoint 準（[§7.3](#73-實驗-b眼睛分割sam-vit-h-vs-sam-21prompt-方框大小)、[§7.7](#77-最終測試coco-val-人工盲標凍結後只評一次)） |
| ⑥ | 可信度分級 | ≥ 30 px 高、20–30 px 中 | COCO train 翻轉一致性：高 → 左右錯置 0.5%、IOD 差中位 2.1%；中 → 2.2%、3.2%（[§7.10](#710-參數依據文獻與分組分析)） |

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
cp .env.example .env            # 可在 .env 修改帳號密碼等設定（見下方環境變數表）
```

**步驟 3：下載模型**（約 3 GB 到 `./models`；只需執行一次）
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

## 5. Docker 部署

映像只包含程式碼、腳本與 `samples/`（5 張範例圖與 CSV），**不含**資料集、模型權重或實驗輸出。模型放在主機的 `./models`（以 volume 掛載），容器**第一次啟動時自動下載**。

**啟動流程**（`scripts/docker-entrypoint.sh`）：
1. 檢查 GPU：沒有可用的 NVIDIA GPU → 顯示錯誤並停止（不會先下載模型）。
2. 檢查 `./models`：缺少任何模型 → 自動執行 `scripts/download_models.sh`（約 3 GB）。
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
3. 左邊顯示標註好的圖（輪廓、眼睛、雙眼距離、右眼連線），右邊用表格列出每隻的雙眼距離與每對的右眼距離。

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
    "每隻雙眼距離_px": [{"編號": 0, "可量測": true, "可信度": "中", "質心": 19.8, "keypoint": 21.3},
                        {"編號": 1, "可量測": true, "可信度": "中", "質心": 26.1, "keypoint": 27.4}],
    "兩兩右眼距離_px": [{"配對": "#0 – #1", "兩隻皆可量測": true, "可信度": "中", "質心": 293.6, "keypoint": 294.3}]
  },
  "animals": [{
    "id": 0, "det_score": 0.92, "box_xyxy": [12.2, 54.6, 317.9, 470.7], "mask_source": "sam2",
    "outline": [[[x, y], "..."]],
    "measurable": true, "confidence": "medium",
    "gate_checks": {"eye_score": true, "nose_score": true, "resolution": true, "frontal": true, "eyes_in_own_mask": true},
    "eyes": {"right": {"keypoint": [268.4, 107.1], "centroid": [268.0, 106.6], "eye_box_xyxy": [265, 102, 272, 112], "outline": ["..."]},
             "left":  {"keypoint": [283.3, 122.2], "centroid": [282.1, 120.5], "eye_box_xyxy": [277, 116, 289, 126], "outline": ["..."]}},
    "IOD_px": {"kp": 21.25, "centroid": 19.81}
  }, "..."],
  "right_eye_pairs": [{"a": 0, "b": 1, "both_measurable": true, "RR_px": {"kp": 294.28, "centroid": 293.57}}]
}
```

- 左右為**動物自己的**左右；單位為像素；建議採用 `centroid`（最終測試中較準，見 §7.7）。
- `可信度` / `confidence`：雙眼距離（keypoint）≥ 30 px 為「高」（`high`）、20–30 px 為「中」（`medium`）；配對取兩隻中較低者（§7.10.4）。
- `outline` 是簡化後的多邊形（`cv2.approxPolyDP`），不是完整 mask。
- `可量測` / `measurable` 為 false 的動物未通過可量測性閘門，**不應採用其量測值**。
- 進階參數：`/v1/measure?flip_check=true` 同時做水平翻轉一致性檢查（時間約 ×2）。

## 7. 消融實驗 (Ablation Study)

完整紀錄（含每一步的假設、觀察與否定的假說）見 [docs/ablation_log.md](docs/ablation_log.md)。以下為各主要模型的比較。

### 7.1 實驗 A：動物輪廓分割（偵測器 × SAM 2 精修）

> **選擇依據：依「貓佔畫面的比例」分組後的比較。**
> 在 500 張外部貓資料（Open Images）上整體看，Mask2Former 比 YOLO 好；但這批貓多是寵物特寫（中位數佔畫面 41%），**COCO 的貓小得多**（中位數 6–10%）。依貓的大小分組後：
>
> | 貓佔畫面 | 隻數 | Mask2Former | YOLO | **YOLO + SAM 2.1** | M2F + SAM 2.1 |
> |---|---|---|---|---|---|
> | **< 15%（COCO 的範圍）** | 68 | 0.698 | 0.702 | **0.746** | 0.732 |
> | 15–35% | 161 | 0.825 | 0.775 | 0.805 | **0.848** |
> | ≥ 35%（特寫） | 344 | **0.954** | 0.897 | 0.922 | 0.948 |
>
> - **在本專案要量測的 COCO 大小範圍內，YOLO + SAM 2.1 與 Mask2Former + SAM 2.1 打平**（ΔAP +0.014，95% CI [−0.060, +0.068]），Mask2Former 的優勢只出現在特寫大貓。
> - 在打平的前提下，YOLO + SAM 2.1 的**黏連率最低**（1.5% vs 1.9%）、**速度快約 30%**，在 COCO 的羊上也**顯著較好**（+0.056）→ 選擇 **YOLO11x-seg + SAM 2.1**。
> - SAM 2.1 精修在小貓上對兩種偵測器都顯著有幫助（YOLO +0.043、M2F +0.034）→ 精修預設開啟。

分割有三組資料，只評估目標類別。YOLO 與 Mask2Former 以 COCO train 訓練，所以 COCO 只用 val。
1. **貓的外部開發集（Open Images V7，500 張）— 主要依據**：以「貓本身」決定分割模型與門檻。Open Images 與 COCO 無關，三個模型都沒用它訓練。
2. **羊（COCO val，47 張、336 隻）— 參考**：COCO val 中多隻同框的羊張數多，實例數是貓的近 10 倍，統計檢定力較高，用來確認結論方向一致。
3. **貓（COCO val，17 張）— 一致性佐證**：這也是最終測試集，所以不拿來做決定。

**貓的外部開發集（Open Images V7）**：500 張、GT 573 隻。
- 篩選：只取「所有貓都有 mask」的圖，避免沒有 mask 的貓被算成誤報。≥2 隻貓的 64 張全部納入，其餘單隻貓以亂數種子 0 抽樣。
- 前處理：影像縮到長邊 640 px，與 COCO 相同。
- 腳本：`tools/build_openimages_cat.py`；實驗以 `DATASET=oi_cat SPECIES=cat python tools/exp_a_animal_seg.py` 執行。

| 設定 | AP | AP50 | AP75 | Boundary IoU | 召回 R@0.5 | 黏連率 | 多隻貓子集 AP（64 張） | ms/img |
|---|---|---|---|---|---|---|---|---|
| Mask2Former Swin-L | 0.888 | 0.968 | 0.929 | 0.613 | **0.969** | 2.6% | 0.684 | 53 |
| YOLO11x-seg | 0.838 | 0.949 | 0.890 | 0.576 | 0.913 | 2.8% | 0.621 | **11** |
| **YOLO11x → SAM 2.1（本專案）** | 0.867 | 0.949 | 0.912 | **0.642** | 0.913 | **1.5%** | 0.702 | 98 |
| M2F → SAM 2.1 | **0.898** | **0.978** | **0.939** | 0.638 | **0.969** | 1.9% | **0.729** | 140 |

**整體而言 Mask2Former 顯著較好，跟 COCO 上的結論不同**（見上方 bootstrap 表）。原因是貓的大小：

| 資料集 | 貓佔畫面比例（中位數） | 佔畫面 < 5% 的貓 |
|---|---|---|
| Open Images 開發集 | **41%**（寵物特寫） | 3% |
| COCO val 的貓（測試集） | 10% | 31% |
| COCO train 貓量測集 | **6%** | 44% |

依貓佔畫面比例分組的 mask AP 見本節開頭的表。

- 在 COCO 大小範圍的貓上兩者**打平**：YOLO+SAM2 − M2F+SAM2 為 +0.014，CI [−0.060, +0.068]。Mask2Former 的優勢來自特寫大貓。
- YOLO 召回較低的原因是**分類錯誤**：它把無毛貓（Sphynx）判成 dog、長毛波斯貓與仰躺的黑貓判成 bear，因為只保留 cat 類別而被丟掉。這會讓該隻貓沒被量測，但不會產生錯誤的量測值。

![exp A cat Open Images](docs/figs/exp_a_compare_cat_oi.jpg)
*第一欄為 Open Images GT；挑選「模型間差異最大」的 6 張，結果全部是 YOLO 漏偵測的非典型貓（無毛、極近特寫、長毛、仰躺）。*

**羊（參考，實例數多）**：COCO val 47 張、GT 336 隻

| 設定 | AP | AP50 | AP75 | AP_S | AP_L | Boundary IoU | 黏連率 | ms/img |
|---|---|---|---|---|---|---|---|---|
| Mask2Former Swin-L | 0.446 | 0.767 | 0.466 | 0.154 | 0.681 | 0.680 | 9.8% | 56 |
| YOLO11x-seg | 0.535 | **0.832** | 0.602 | 0.270 | **0.730** | 0.722 | 4.4% | **16** |
| **YOLO11x → SAM 2.1** | **0.552** | 0.831 | **0.607** | **0.304** | 0.728 | **0.733** | **3.7%** | 115 |
| M2F → SAM 2.1 | 0.495 | 0.774 | 0.557 | 0.229 | 0.708 | 0.725 | 7.3% | 155 |

**貓（COCO val，一致性佐證；也是最終測試集）**：17 張、GT 35 隻

| 設定 | AP | AP50 | AP75 | AP_S | AP_L | Boundary IoU | 黏連率 | ms/img |
|---|---|---|---|---|---|---|---|---|
| Mask2Former Swin-L | 0.651 | 0.970 | 0.688 | 0.252 | 0.722 | 0.571 | 8.8% | 56 |
| YOLO11x-seg | 0.696 | **0.999** | **0.784** | 0.550 | 0.718 | 0.618 | 6.7% | **22** |
| **YOLO11x → SAM 2.1** | **0.709** | 0.970 | 0.763 | **0.601** | **0.735** | **0.635** | **3.3%** | 111 |
| M2F → SAM 2.1 | 0.652 | 0.938 | 0.676 | 0.303 | 0.700 | 0.602 | 8.8% | 144 |

配對 bootstrap（以圖片為單位重抽 2000 次）的 ΔAP 與 95% CI：

| 比較 | **貓（Open Images，佔畫面 < 15%）— 主要依據** | 貓（Open Images，全部） | 羊（COCO val）— 參考 | 貓（COCO val）— 佐證 |
|---|---|---|---|---|
| YOLO − M2F | +0.004 [−0.053, +0.063] | **−0.049** [−0.070, −0.031] | **+0.090** [+0.049, +0.124] | +0.045 [−0.043, +0.122] |
| YOLO+SAM2 − YOLO | **+0.043** [+0.026, +0.070] | **+0.029** [+0.019, +0.039] | +0.016 [+0.000, +0.030] | +0.013 [−0.034, +0.068] |
| YOLO+SAM2 − M2F+SAM2 | +0.014 [−0.060, +0.068] | **−0.031** [−0.046, −0.013] | +0.056 [+0.021, +0.084] | +0.057 [+0.002, +0.116] |

偵測信心門檻（IoU 0.5 匹配的 precision / recall）：

| | conf ≥ 0.15 | **conf ≥ 0.25** | conf ≥ 0.35 | conf ≥ 0.5 |
|---|---|---|---|---|
| 貓 YOLO（COCO val） | .95 / 1.00 | **1.00 / .97** | 1.00 / .91 | 1.00 / .86 |
| 羊 YOLO（COCO val） | .72 / .84 | **.80 / .79** | .85 / .76 | .89 / .72 |
| 貓 YOLO（Open Images） | .96 / .95 | **.98 / .94** | .99 / .93 | .99 / .91 |

以 F1 掃描 0.05–0.70：貓（Open Images）最佳 0.30，**0.25 與最佳差 −0.0008，CI [−0.004, +0.002]，在平台內**（平台約 0.20–0.35）。羊上最佳也是 0.30，但 0.25 差 −0.013 且顯著。以目標物種（貓）決定 → 0.25 維持。精修一致性門檻 0.5 在兩組資料上都位於平台內（見 §7.9）。

視覺比較（第一欄為 COCO GT；挑選方式為「模型間差異最大」的圖，不挑好看的，所以也包含 Mask2Former 較好的例子）：

![exp A cat](docs/figs/exp_a_compare_cat.jpg)
![exp A sheep](docs/figs/exp_a_compare_sheep.jpg)

**結論**：
- 偵測器採 **YOLO11x-seg + SAM 2.1**，**主要依據是依貓大小分組的比較**：在 COCO 大小範圍（佔畫面 < 15%）的貓上與 Mask2Former + SAM 2.1 打平；在打平的前提下再考慮黏連率最低、速度快約 30%、羊上顯著較好。**特寫大貓**（佔畫面 > 15%）時 Mask2Former 較好；若應用場景以寵物特寫為主，建議改用 Mask2Former + SAM 2.1。
- 輪廓精修用 **SAM 2.1（預設開啟、可關閉）**：在貓的外部開發集上顯著有幫助（YOLO +0.029、小貓 +0.043），增益集中在小目標與邊界。
- **SAM 2 無法修正錯誤的偵測框**：M2F 把兩隻黏在一起時，M2F→SAM2 仍然黏連。
- conf 0.25：在貓的外部開發集上位於 F1 最佳平台內；0.5 會漏掉 14% 的 COCO 貓。

### 7.2 姿態模型：用哪個模型找眼睛的點？

**問題**：ViTPose++ 有兩種輸出頭可選：在**人類**照片上訓練的人體版，和在**動物**照片上訓練的 AP-10K 動物版。找貓的眼睛該用哪一個？

**結論：用動物版（AP-10K）。人體版會把貓的雙眼距離量短約 8.5%，動物版只差 2%。**

資料：Animal-Pose 貓 196 隻（有人工標的眼睛位置，與模型訓練資料無重複）。

| 比什麼 | 人體版 | **動物版 AP-10K（採用）** |
|---|---|---|
| 眼睛的點離正確位置多遠（NME，越小越好） | **0.081** | 0.097 |
| 量出的雙眼距離平均偏多少（越接近 0 越好） | **−8.5%（偏短）** | +2.0% |
| 雙眼距離的平均誤差（MAPE） | 9.0% | **5.1%** |
| 加上 SAM 眼睛分割之後，雙眼距離平均偏多少 | −4.5% | **−1.1%** |

**怎麼讀這張表**：
- 單看「點準不準」，人體版其實略好。
- 但人體版會把**兩眼一起往臉中間拉**，所以兩點之間的距離固定變短。這種錯誤每次都一樣，看起來很穩定，只有和人工標註比對才看得出來。
- 我們要量的是**距離**，不是單一點的位置，所以選距離偏差小的動物版。
- NME = 點的誤差 ÷ 真實雙眼距離，用來讓大貓、小貓可以放在一起比較。

參考：羊上同樣的現象更明顯，人體版偏短 19.5%，動物版 +1.6%。

### 7.3 實驗 B：眼睛分割（SAM ViT-H vs SAM 2.1、prompt 方框大小）

資料為 Animal-Pose test（外部 GT，已檢查與 AP-10K 訓練集無重複）。以 GT bbox 輸入 pose，隔離偵測誤差。
- 眼睛 prompt = ViTPose 眼點（正點）+ 以眼點為中心、半邊長 `h·IOD_pred` 的方框。
- e = ‖p − g‖ / IOD_gt。

**掃描方框大小，貓（主要依據）**（Animal-Pose test 貓 200 隻，雙眼可見 196）：

| h | 設定 | 成功率 | NME | PCK@0.1 | PCK@0.2 | IOD MAPE | BA ±1.96SD | mask 面積/IOD² |
|---|---|---|---|---|---|---|---|---|
| — | keypoint | 100% | 0.097 | 62.8% | 93.6% | 5.1% | ±4.5 | — |
| 0.10 | SAM 2.1 multi | 82.1% | 0.080 | 73.9% | 96.6% | 5.0% | ±4.5 | 0.054 |
| 0.15 | SAM 2.1 multi | 99.5% | 0.067 | 82.6% | 97.4% | 5.2% | ±5.2 | 0.093 |
| **0.20** | **SAM 2.1 multi** | **100%** | **0.061** | **88.0%** | 98.0% | 4.9% | ±5.0 | 0.129 |
| 0.20 | SAM 2.1 single | 99.0% | 0.062 | 86.3% | 99.0% | **4.6%** | ±4.7 | 0.121 |
| 0.25 | SAM 2.1 multi | 100% | 0.063 | 87.0% | 98.5% | 5.0% | ±6.4 | 0.147 |
| 0.30 | SAM 2.1 multi | 100% | 0.066 | 84.4% | 98.0% | 4.9% | ±4.9 | 0.172 |

**參考（羊）：原設定 h = 0.30 時，SAM 質心反而比 keypoint 差**（Animal-Pose test 羊，雙眼可見 128 隻）：

| 方法 | mask 成功率 | NME | PCK@0.1 | IOD MAPE | BA ±1.96SD | mask 面積/IOD² |
|---|---|---|---|---|---|---|
| keypoint | 100% | **0.094** | **62.9%** | **6.2%** | **±13.4 px** | — |
| SAM-H multi | 96.9% | 0.126 | 45.2% | 12.7% | ±23.3 | 0.196 |
| SAM-H single | 91.4% | 0.112 | 53.8% | 11.8% | ±21.1 | 0.136 |
| SAM 2.1 multi | 98.4% | 0.125 | 39.3% | 10.9% | ±23.4 | 0.260 |
| SAM 2.1 single | 95.3% | 0.105 | 54.9% | 9.2% | ±23.8 | 0.218 |

原因：方框太大時，SAM 切到的是整個眼周區域（含眼眶毛、耳根），不是眼球。

羊掃描後的最佳值為 h = 0.10（SAM 2.1 multi NME 0.069，keypoint 0.094）。羊眼相對 IOD 較小（mask 面積/IOD² 0.035 vs 貓 0.13），最佳方框也較小 → 方框大小是物種先驗。

統計檢定：

| | **貓（主要依據）** | 羊（參考） |
|---|---|---|
| 2-fold CV ×50 held-out NME（SAM vs keypoint） | **0.062 vs 0.097（−37%）** | 0.073 vs 0.094 |
| CV 選中的設定 | sam2_multi@0.20（56 次）、samH_single@0.25（35 次） | sam2_multi@0.10（97/100 次） |
| 配對 bootstrap ΔNME（採用設定 vs kp） | −0.037 [−0.042, −0.032] | −0.021 [−0.025, −0.017] |
| Δ\|IOD 相對誤差\| | −0.002 [−0.008, +0.004]（不顯著） | +0.003 [−0.002, +0.009]（不顯著） |
| 眼睛分割耗時 | — | SAM-H 241 ms vs **SAM 2.1 83 ms** |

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

### 7.5 可量測性閘門：哪些貓不能量？

**問題**：貓側臉、離太遠或被擋住時，模型還是會「猜」出看不到的那隻眼睛，而且照樣給高信心分數。量這種貓會得到錯的距離，所以要先判斷「這隻能不能量」，不能量的就不報數字。

**為什麼不能只看信心分數**：模型對看不到的眼睛**一律**給出 ≥ 0.5 的分數。Animal-Pose 上人工標為「看不到」的 73 個眼睛，100% 都拿到 ≥ 0.5。這個數字來自羊，因為貓幾乎沒有看不到的眼睛。所以改用幾何條件來判斷。

**5 個條件**（全部通過才量）。被擋下的隻數來自 COCO 貓量測集 1145 隻，一隻可能同時被多個條件擋下：

| 條件 | 擋什麼 | 被擋下的貓 |
|---|---|---|
| 雙眼信心分數 ≥ 0.5 | 模型完全找不到眼睛 | 175 隻 |
| 鼻子信心分數 ≥ 0.5 | 找不到臉 | 134 隻 |
| 雙眼距離 ≥ 20 px（v3.1；v3 為 15 px） | 臉太小。非文獻值，是用 COCO train 依雙眼距離分組實測：20 px 以下約 10% 左右眼搞反，20 px 以上降到 3–5%（§7.10.1） | 553 隻（以 15 px 計） |
| 正面度 ≥ 0.90 | 側臉。正面度 = 雙眼距離 ÷ 眼到鼻的平均距離，側臉時雙眼距離縮短，這個比值會變小 | 425 隻 |
| 雙眼都在自己的輪廓內 | 眼睛點跑到後面另一隻貓的臉上（v3 發現的失敗案例） | 65 隻 |

**為什麼要有「雙眼距離 ≥ 20 px」這條規則**：
- **人臉已經有對應的國際規則**：ISO/IEC 19794-5 / 39794-5（護照等人臉影像交換格式）規定，人臉影像的雙眼距離至少要 90 px，建議 120 px 以上 [[1]](#參考文獻)。意思是像素太少時，影像裡的資訊不足以可靠地使用這張臉。
- **貓也需要對應的規則**：道理相同。眼睛定位總有幾個像素的誤差，臉越小，這個誤差佔距離的比例越大；而且眼睛本身只剩幾個像素時，模型容易左右搞反，或把斑紋、陰影當成眼睛。
- **但數值不能直接套用 90 px**：ISO 的 90 px 是為了人臉**辨識**（認出是誰），需要五官細節；我們只需要**找出眼睛的位置**，要求低得多。目前也沒有針對動物眼睛定位的標準，所以 20 px 由下面的實驗決定。

**決定 20 px 的實驗：COCO train 依雙眼距離分組，看翻轉一致性**
- **做法**：把同一張照片左右翻轉後再量一次。量測可靠的話，翻轉後雙眼距離應該不變，而且模型要正確地把左右眼對調（貓的左眼在翻轉後變成右眼）。如果翻轉前後判斷的左右不一致，代表模型在這隻貓身上分不清左右眼，記為「左右錯置」。
- **為什麼用這個方法**：不需要人工標註，所以可以用大量的 COCO train 貓，不會動到測試集（val）。
- **資料**：COCO train 中通過其他閘門條件的貓，依 keypoint 量出的雙眼距離分組。

| 雙眼距離 | 隻數 | **左右錯置（質心）** [95% CI] | 左右錯置（keypoint） | 翻轉後雙眼距離差（中位數，質心） |
|---|---|---|---|---|
| 10–12 px | 40 | 10.8% [2.7, 21.6] | 10.0% | 7.9% |
| 12–15 px | 44 | 14.6% [4.9, 26.8] | 9.3% | 7.4% |
| 15–18 px | 51 | **12.2%** [4.1, 22.4] | 10.0% | 6.5% |
| 18–20 px | 22 | 9.1% [0.0, 22.7] | 9.1% | 3.7% |
| **20–25 px** | 80 | **5.1%** [1.3, 10.3] | 6.3% | 4.1% |
| 25–30 px | 65 | 3.1% [0.0, 7.7] | 4.6% | 2.3% |
| ≥ 30 px | 223 | 0.0% [0.0, 0.0] | 0.9% | 2.1% |

（為了看到 15 px 以下的小臉，這次執行暫時把下限放寬到 10 px（v4）。信賴區間以 bootstrap 計算。用凍結版 v3 重跑 15 px 以上各組，趨勢相同；完整數字見 [ablation log §10.5](docs/ablation_log.md)、`tools/param_audit_coco_train.py`。）

**怎麼讀這張表**：
- 原本的 15 px 不是分界：15–18 px 的貓左右錯置仍有 12%，和 10–15 px 一樣差。
- 到 **20 px 以上**，錯置率才明顯降到 3–5%，30 px 以上為 0。所以下限定在 20 px。
- 18–20 px 這組只有 22 隻，信賴區間很寬（0–23%），無法單獨判斷，所以不把下限定在 18 px。
- 變好是連續的，沒有明確的懸崖，所以 20 px 以上再分成「高（≥ 30 px）/ 中（20–30 px）」兩級可信度（§7.10.4），不再一刀切。

**要揭露的限制**：
- 20 px 是看了 train 的分組結果之後才選的，事前登記的準則（「各組 ≤ 參考組 ×1.5」）因參考組錯置率為 0 而無法使用。沒有用到 val。
- 翻轉一致性只證明**精密度**（同一隻量兩次是否一致），不證明準確度。
- 另外試過把 Animal-Pose 貓的影像縮小來模擬小臉，結果太樂觀（10 px 時誤差只增加 19%），因為真實的小臉還有模糊、壓縮、遮擋，所以以 COCO 真實小臉的結果為準（§7.10.1）。

**效果（貓）**：

| | 通過閘門 | 沒通過 |
|---|---|---|
| COCO 貓量測集 | 457 / 1145 隻（39.9%） | 688 隻 |
| 左右翻轉圖片後，雙眼距離變了多少（中位數，越小越穩定） | **2.9%** | 14.5% |
| 通過者左右眼搞反的比例 | keypoint 3.7%，質心 2.2% | — |

**正面度門檻 0.90 的來源**：
- 在**羊**上用交叉驗證選出。36% 的羊至少有一眼看不到（側臉或被擋），門檻高低的差別才看得出來。
- 貓 98% 是正臉，門檻幾乎不影響結果：在 Animal-Pose 貓上，0.90 時 precision 100%、recall 99.0%，只漏掉 196 隻中的 2 隻；貓自己的最佳值 0.70 是 100% / 100%。兩者只差 2 隻，0.90 位於平台內，所以沿用。
- pipeline 已凍結，不在看過測試結果後改門檻。

**限制**：開發集的貓幾乎都睜眼、正臉，只有 4 隻有一眼看不到，所以開發集很難測出閘門擋不擋得住。在真實的 COCO 最終測試上，閘門 precision 只有 73.7%：誤放的 5 隻中有 4 隻是**閉眼睡覺的貓**（§7.7）。

### 7.6 整體結果（COCO 貓量測集：val 17 + train 495 張）

| 項目 | v3（最小 IOD 15 px） | **v3.1（預設，20 px + 可信度）** |
|---|---|---|
| val 輪廓 | mask AP **0.714**（AP50 0.970），匹配 GT IoU 中位 0.897 | 同左（分割不受影響） |
| 通過閘門 | 457 / 1145 隻（39.9%） | 382 / 1145 隻（33.4%）；可信度 高 233、中 155（含 val） |
| R–R 配對（人工排除拼貼 / 鏡像 / 畫作後） | 131 對 | 96 對（高 45、中 51） |
| IOD 中位（kp / centroid） | 30.2 / 30.9 px | 34.8 / 34.6 px |
| 眼睛 mask 成功率 | 96.5% | 99.5% |
| 翻轉一致性（通過者，質心） | IOD 差中位 2.8%；左右錯置 2.2% | IOD 差中位 **2.5%**；左右錯置 **1.4%** |
| 翻轉一致性（R–R） | 差中位 0.7–0.9% | 0.7–0.9% |
| 估計不確定度（由 Animal-Pose 貓 GT 換算） | R–R 1σ：質心 ±2.4 px、kp ±3.5 px；IOD MAPE 4.9% / 5.1% | R–R 1σ：質心 ±2.7 px、kp ±4.0 px（以 IOD 中位換算，臉較大所以 px 值較大） |
| 速度 | 135 ms/張（RTX 4090） | 同左 |

v3.1 用量測數量換精密度：少量 16% 的貓、27% 的配對，換到左右錯置 2.2% → 1.4%。

測試資料 CSV 範例在 `samples/csv/`：

| 檔案 | 內容 |
|---|---|
| `v3.1_cat_per_animal_sample.csv` | v3.1（預設）每隻：val 全部 + train 50 筆，含 `confidence`（可信度）欄位 |
| `v3.1_cat_pairs_sample.csv` | v3.1 每對，含 `confidence` |
| `v3_cat_per_animal_sample.csv`、`v3_cat_pairs_sample.csv` | v3（凍結版本）同上 |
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

**v3.1 的重新評估（第二次使用測試集，揭露）**：v3.1 的最小雙眼距離 20 px 是依 COCO **train** 的分析決定的，沒有用到 val 標註；拉高門檻只會移除貓、不會產生新的量測值。重算結果（`samples/gt/final_test_v3.1.txt`）：

| | v3（凍結時的第一次評估） | v3.1 |
|---|---|---|
| 閘門通過 / 正確（GT 雙眼可見） | 19 / 14 | 17 / 12 |
| 閘門 precision / recall | 73.7% / 77.8% | 70.6% / 66.7% |
| 通過者 質心 PCK@0.1 / IOD MAPE | 67.9% / 5.9% | 62.5% / 6.4% |
| R–R（4 對）質心 MAPE | 0.99% | 0.99% |

被 v3.1 移除的 2 隻（雙眼距離 15–20 px）在這裡其實量得很準，所以 val 上的數字略差；但 val 只有 12–14 隻，這個差異沒有統計意義。v3.1 的依據是大量資料上的精密度（§7.10）。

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

### 7.9 全參數系統化檢查

目標：pipeline 的**每一個參數**都要有系統性的依據，而不是隨意設定。pipeline 已凍結、最終測試已用掉 COCO val，所以只在**開發資料**上檢查，並在執行前把準則與判讀規則寫進 ablation log §10（事前登記）：目前值落在最佳值的平台內（與最佳值的 bootstrap CI 包含 0）→ 維持；明顯偏離 → 記錄並討論。

| 參數 | 目前值 | 開發資料 | 準則 | 結果 |
|---|---|---|---|---|
| 偵測器 / 精修 | YOLO11x-seg + SAM 2.1 | Open Images 貓（依大小分組）、COCO val 羊 | mask AP | ✅ COCO 大小範圍的貓上與 M2F+SAM2 打平，另有黏連率與速度優勢（§7.1）；特寫大貓時 Mask2Former 較好 |
| 偵測信心 | 0.25 | Open Images 貓 500 張 | F1 | ✅ 平台內（最佳 0.30，差 −0.0008） |
| 精修一致性 IoU | 0.5 | Open Images 貓、COCO val 羊 | mask AP | ✅ 平台內（貓 0–0.6、羊 0.5–0.7） |
| 眼睛 prompt 方框 | 貓 0.20 | Animal-Pose 貓 | NME，CV | ✅ §7.3、§7.8 |
| 正面度 | 0.90 | Animal-Pose 羊 / 貓 | recall ≥ 95% 下 precision 最高，CV | ✅ 平台內（羊 0.85–0.95；貓最佳 0.70，差 2/196 隻） |
| 眼睛 kp 分數 | 0.5 | COCO train 貓（翻轉一致性，無標註） | 翻轉後 IOD 差 | ✅ 0.5 位於轉折點：< 0.5 的 IOD 差 26–49%，≥ 0.6 為 6%（Animal-Pose 上所有 GT 可見眼分數 ≥ 0.76，無法判別） |
| 鼻 kp 分數 | 0.5 | 同上 | 同上 | ✅ 對貓從未單獨起作用（保留無害） |
| 方框最小半邊長 | 3 px | Animal-Pose | 是否被其他條件涵蓋 | ✅ 只在 IOD < 15 px 時觸發，已被最小 IOD 擋下 |
| 眼在自身輪廓內的半徑 | 0.15·IOD | Animal-Pose 貓；文獻（OKS） | 正確 kp 誤差的 p99；OKS 換算 | ⚠️ 開發資料 0.32、文獻 0.28；只影響 COCO train 3/459 隻、val 0 隻 → 維持（§7.10） |
| 最小 IOD | **20 px（v3.1）** | 文獻；Animal-Pose 縮小影像；v4 實驗；COCO train 分組 | 見 §7.10 | ✅ 由 v3 的 15 px 改為 20 px，並加上可信度分級（§7.10） |
| 眼睛 mask 面積上限 | 1.2×方框 | Animal-Pose 貓 / 羊；文獻（SAM） | NME，CV | ✅ 與 SAM 論文的標準選法無顯著差異 → 維持（§7.10） |

- 腳本：`tools/param_audit_seg.py`、`param_audit_gpu.py`、`param_audit_gate.py`、`param_audit_eye.py`、`param_audit_coco_train.py`；細節見 [ablation log §10](docs/ablation_log.md)。
- 過程中發現並修正的分析錯誤：解析度實驗最初是非配對比較（縮小後的子集都是較大的臉，看起來反而更準），已改為同一批動物縮小前後的配對比較。
- 最小 IOD 因此改為 20 px（v3.1）；輪廓內半徑維持 0.15（與文獻值 0.28 的差異影響極小），詳細依據見 §7.10。

### 7.10 參數依據：文獻與分組分析

v3 中有 3 個參數最初是**我預先設定的經驗值**（最小雙眼距離 15 px、眼睛在自身輪廓內的容許半徑 0.15、眼睛 mask 面積上限 1.2）。這一節逐一說明找到的文獻、文獻不足時做了什麼分析，以及最後怎麼決定。

#### 7.10.1 最小雙眼距離：20 px

**文獻只給出大方向，沒有針對動物眼睛定位的門檻：**

| 文獻 | 內容 | 對本專案的意義 |
|---|---|---|
| ISO/IEC 19794-5 / 39794-5（人臉影像交換格式）[[1]](#參考文獻) | 護照等人臉影像要求雙眼距離 ≥ 90 px（建議 120 px 以上） | 用於人臉**辨識**，比「找出眼睛位置」嚴格得多，不能直接套用 |
| Peepers & Pixels（2025）[[2]](#參考文獻) | 雙眼距離 10 px 以下時，人類辨識人臉的正確率降到接近亂猜 | 10 px 附近資訊已嚴重不足 |
| 低品質人臉辨識綜述 [[3]](#參考文獻)、S2LD（CVPRW 2020）[[4]](#參考文獻) | 臉小於約 32×32 px 時，臉部關鍵點偵測與辨識明顯變差；沒有公認的單一門檻 | 崩壞發生在「十幾 px」的雙眼距離附近 |

**因此改用資料決定，共做了三步：**

1. **縮小影像模擬（Animal-Pose 貓，開發資料）**：把同一批貓縮小到指定雙眼距離做配對比較，預測 10 px 時誤差只增加 19%。
2. **v4 實驗（真實 COCO 資料）**：把下限放寬到 10 px，新增的 88 隻小臉（中位 12 px）左右錯置 **13.4%**（原本的貓 3.1%）。→ 縮小影像**低估**了真實小臉的難度（真實小臉還有模糊、壓縮、遮擋）。
3. **COCO train 依雙眼距離分組的翻轉一致性**（不需要標註、不是測試集）：

| 雙眼距離 | 隻數（v3） | 左右錯置（質心） | 左右錯置（keypoint） | 翻轉後 IOD 差中位（質心） |
|---|---|---|---|---|
| 10–15 px（v4） | 84 | 11–15% | 9–10% | 7–8% |
| **15–18 px** | 51 | **12–13%** | **10%** | 4.5–6.5% |
| 18–20 px | 22 | 0–9% | 9% | 4% |
| 20–25 px | 79 | 3–5% | 5–6% | 4% |
| 25–30 px | 65 | 2–3% | 5% | 2.5% |
| ≥ 30 px | 221 | 0–0.5% | 1% | 2.1% |

- **15 px 不是資料上的分界**：15–18 px 的左右錯置跟 12–15 px 一樣高；大約要到 **20 px 以上**才明顯下降。精密度隨解析度連續變好，沒有單一的懸崖。
- 揭露：事前登記的準則（「各組 ≤ 參考組 ×1.5」）因為參考組錯置率為 0 而無法使用；20 px 是看了 train 分組結果後選的（沒有用到 val）。
- **決定**：下限改為 **20 px**（v3.1），並依雙眼距離加上**可信度標記**（見 7.10.4）。

#### 7.10.2 眼睛在自身輪廓內的容許半徑：維持 0.15（文獻值 0.28）

**有文獻可以直接換算。** COCO [[5]](#參考文獻) 與 AP-10K [[6]](#參考文獻) 都用 OKS（Object Keypoint Similarity）評估關鍵點，並給每種關鍵點一個「標註容許誤差」σ。眼睛的 σ 在兩個資料集都是 **0.025**（AP-10K 設定檔 [[7]](#參考文獻)）。單點相似度的定義為

$$KS = \exp\!\left(-\frac{d^2}{2\,s^2\,\kappa^2}\right),\qquad \kappa = 2\sigma,\quad s = \sqrt{\text{物件面積}}$$

解出 $d = \kappa\, s \sqrt{2\ln(1/KS)}$。在 COCO 可量測的貓上 $\sqrt{\text{輪廓面積}} \approx 4.81 \times$ 雙眼距離，因此：

| 單點相似度 KS | 容許距離 |
|---|---|
| **0.5**（COCO AP@0.5 的標準） | **0.28 × 雙眼距離**（四分位 0.24–0.35） |
| 0.1 | 0.52 × 雙眼距離 |

- 開發資料（Animal-Pose 貓，正確定位的 keypoint 誤差第 99 百分位）得到 0.32，與文獻值 0.28 一致。
- v3 的 0.15 比文獻嚴格。但改成 0.28–0.32 只影響 COCO train 3/459 隻（這 3 隻翻轉後本來就不穩定）、val 0 隻，**對報告的量測值沒有影響**，因此維持 0.15，並在此註明文獻值。

#### 7.10.3 眼睛 mask 的選擇規則：維持「含 keypoint、面積 ≤ 1.2 倍方框、取最高分」

**文獻沒有支持「面積上限」，但有標準做法**：Segment Anything [[8]](#參考文獻) 對單點提示輸出 3 個候選 mask，並以模型預測的 IoU 分數排序，標準做法是**取分數最高者**。在開發資料上比較（NME，越低越好）：

| 規則 | 貓 | 羊 |
|---|---|---|
| SAM 標準（最高分、不設上限） | 0.0594 | 0.0708 |
| **v3（含 kp、≤ 1.2 倍、最高分）** | 0.0608（差 +0.0014，95% CI [−0.0011, +0.0035]） | 0.0714（差 +0.0006，CI [−0.0019, +0.0029]） |
| v4（含 kp、≤ 2.0 倍、最高分） | 0.0588 | 0.0717 |

三種規則在兩個物種上都**沒有顯著差異**，所以維持 v3 的規則；它在 SAM 標準做法之外多加的限制，作用是防止候選 mask 涵蓋整個眼周區域。

#### 7.10.4 可信度標記

通過閘門的每隻貓，依 keypoint 雙眼距離附上可信度；兩隻貓的右眼距離取兩者中較低的可信度。數值來自 COCO train 的翻轉一致性：

| 可信度 | 雙眼距離 | 左右錯置（質心） | 翻轉後 IOD 差 中位 / p90 |
|---|---|---|---|
| 高 | ≥ 30 px | 0.5% | 2.1% / 9.9% |
| 中 | 20–30 px | 2.2% | 3.2% / 12.6% |

輸出位置：JSON / CSV 的 `confidence`（`high` / `medium`）、API 摘要與網頁表格的「可信度」、標註圖上的 `OK high` / `OK medium`。這是量測學中「依量測條件報告不確定度」的做法：不丟掉 20–30 px 的量測值，而是讓使用者知道它的可靠程度。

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
      - 輪廓模型（YOLO11x-seg + SAM 2.1）：由實驗 A 決定，**最終依據是 Open Images 貓依大小分組的比較**（COCO 大小範圍內與 Mask2Former + SAM 2.1 打平，黏連率較低、較快）。
      - 兩個防護（精修一致性、眼睛須在自身輪廓內）：來自 COCO 冒煙測試的失敗案例；門檻為事前設定的保守值，未在 GT 上調整。其中 1 張（63552）屬於 val，已揭露並做排除敏感度分析。
      - 拼貼 / 鏡像 / 畫作：人工排除。
    - 調整完後**凍結 pipeline**（記錄 sha256），再由人工盲標 COCO val 17 張 / 35 隻作為最終測試，只評一次。COCO test2017 的標註不公開，所以以 val 作為測試集。
    - 最終測試確認了開發集的結論（質心優於 keypoint：NME 中位 0.053 vs 0.117），也發現開發集看不到的問題（閉眼的貓、偵測合併）。
12. **視覺化比較**：第一欄一律放 Ground Truth。挑圖用「模型間差異最大」或固定亂數種子，不挑好看的。
13. **每個參數都要有依據**：v3 有幾個參數最初是經驗值。之後逐一做系統性檢查（§7.9）並查文獻（§7.10）：文獻能直接給數值的（OKS 容許誤差）就換算；文獻只給方向的（量測下限）就用真實資料分組分析；結果把量測下限從 15 px 改為 20 px（v3.1），並依解析度標示可信度，而不是只丟掉資料。

### 8.2 量測方法與公式

- 眼睛中心：
  - `kp` = ViTPose keypoint
  - `centroid` = (1/|M|) Σ_{(x,y)∈M} (x, y)，M 為 SAM 2 眼睛 mask
- **雙眼距離** IOD_i = ‖L_i − R_i‖₂
- **右眼距離** R–R_ij = ‖R_i − R_j‖₂（同圖所有 i < j 的配對，兩隻皆須通過閘門）
- **正面度** = IOD / mean(‖L − N‖, ‖R − N‖)，N 為鼻點
- **誤差傳播**：兩隻動物的誤差獨立時，σ_RR ≈ √2 · σ_1D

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

## 9. 已知限制

1. **拼貼圖、鏡像、畫作**：COCO 的 cat 標註不保證是同一場景的真實動物。拼貼 11 張、鏡子或倒影 6 張只排除 R–R；畫作或印刷品 4 張整張排除。這些是**人工排除**的（清單在 `configs/cat_exclusions.json`）。這些圖全部通過閘門與翻轉檢查，目前 pipeline 無法自動辨識。對新影像使用 API 時，使用者需自行確認。
2. 凍結前曾看過 3 張 val 圖（39769、49810、63552）；最終測試已另報排除這 3 張的敏感度分析（§7.7），結論不變。
3. 人工 GT 只由一人標一次，無法估計標注者本身的誤差。
4. val 樣本小（17 張 / 35 隻；兩隻皆通過閘門的 R–R 只有 **4 對**），R–R 的最終測試信賴區間很寬，只能當佐證。
5. **閉眼**：閘門無法辨識閉眼睡覺的貓（最終測試的 5 隻誤放中有 4 隻是閉眼）。開發集 Animal-Pose 幾乎都是睜眼正臉，所以開發時沒有發現。
6. **偵測合併 → 身分錯置**：兩隻重疊的貓被 YOLO 合成一個偵測時，眼睛可能被算給錯的那隻（最終測試 1/14）。
7. 只有**像素**單位：沒有相機參數，R–R 是影像平面距離，不是 3D 距離。
8. 3/4 側臉：正面度單一指標的分辨力有限。
9. 眼睛 prompt 方框為物種先驗（貓 0.20、羊 0.10），換物種需重新調整。
10. **非典型外觀的貓可能被漏掉**：YOLO 會把無毛貓（Sphynx）判成 dog、長毛波斯貓或仰躺的黑貓判成 bear（§7.1），因為只保留 cat 類別而不會被量測。
11. **寵物特寫照片**：貓佔畫面 > 15% 時 Mask2Former + SAM 2.1 的輪廓較好（§7.1）；本專案依 COCO 的貓大小選 YOLO。
12. **量測下限 20 px 是依資料選的，沒有真實 GT 直接驗證**：依據是 COCO train 的翻轉一致性（精密度），不是準確度；最終測試中 20 px 以下的貓太少，無法驗證（§7.10.1）。20–30 px 的量測值標為「中」可信度。
13. **兩個參數保留經驗值**：眼睛在自身輪廓內的半徑 0.15（文獻換算 0.28）、眼睛 mask 面積上限 1.2（SAM 標準做法不設上限）。兩者與文獻做法的差異經檢查後影響極小或不顯著（§7.10.2、§7.10.3）。

## 10. 專案結構

```
├── pipeline.py              # 主流程 v3（已凍結）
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
│   └── make_arch_fig.py, make_comparison_figs.py, make_eye_compare_fig.py
├── scripts/                 # download_models.sh、prepare_coco.sh
├── configs/cat_exclusions.json
├── samples/                 # 範例圖（images/，含 SOURCES.csv）、視覺化（vis/）、CSV（csv/）
├── docs/                    # architecture.{md,png}、design_notes.md、ablation_log.md、figs/
├── Dockerfile, docker-compose.yml, .dockerignore
├── requirements.txt, .env.example
```

## 11. 授權與資料來源

- **YOLO11 / ultralytics 為 AGPL-3.0**。本專案（含 API 服務）若公開部署，需以 AGPL 相容方式提供原始碼。
- SAM 2：Apache-2.0。ViTPose：Apache-2.0。AP-10K head 權重來自 easy_ViTPose。
- `samples/images/` 的 5 張圖來自 COCO val2017（Flickr，各圖授權見 `samples/images/SOURCES.csv`）。
- 外部 GT：Animal-Pose（Cao et al., ICCV 2019）。不隨本 repo 散佈。

## 參考文獻

1. ISO/IEC 19794-5:2005 / ISO/IEC 39794-5:2019, *Information technology — Biometric data interchange formats — Face image data*（標準本文需付費；雙眼距離要求的整理引自 [State of the Art of Quality Assessment of Facial Images](https://arxiv.org/abs/2211.08030), 2022）。
2. [Peepers & Pixels: Human Recognition Accuracy on Low Resolution Faces](https://arxiv.org/abs/2503.20108), 2025.
3. Li et al., [Face Recognition in Low Quality Images: A Survey](https://arxiv.org/abs/1805.11519), 2018.
4. Kumar & Chellappa, [S2LD: Semi-Supervised Landmark Detection in Low-Resolution Images and Impact on Face Verification](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w45/Kumar_S2LD_Semi-Supervised_Landmark_Detection_in_Low-Resolution_Images_and_Impact_on_CVPRW_2020_paper.pdf), CVPR Workshops 2020.
5. COCO Consortium, [Keypoint Evaluation（OKS 定義與各關鍵點 σ）](https://cocodataset.org/#keypoints-eval).
6. Yu et al., [AP-10K: A Benchmark for Animal Pose Estimation in the Wild](https://arxiv.org/abs/2108.12617), NeurIPS 2021 Datasets and Benchmarks.
7. AP-10K 資料集設定（OKS σ，眼睛 = 0.025），MMPose 格式：[`configs/_base_/datasets/ap10k.py`](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py).
8. Kirillov et al., [Segment Anything](https://arxiv.org/abs/2304.02643), ICCV 2023.
9. Ravi et al., [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714), 2024.
10. Xu et al., [ViTPose++: Vision Transformer for Generic Body Pose Estimation](https://arxiv.org/abs/2212.04246), TPAMI 2023.
11. Cao et al., [Cross-Domain Adaptation for Animal Pose Estimation（Animal-Pose 資料集）](https://arxiv.org/abs/1908.05806), ICCV 2019.
12. Kuznetsova et al., [The Open Images Dataset V4](https://arxiv.org/abs/1811.00982), IJCV 2020；本專案使用 [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) 的實例分割標註。
13. Cheng et al., [Mask2Former: Masked-attention Mask Transformer for Universal Image Segmentation](https://arxiv.org/abs/2112.01527), CVPR 2022.
14. Ultralytics, [YOLO11](https://docs.ultralytics.com/models/yolo11/), 2024.
15. Lin et al., [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312), ECCV 2014.
