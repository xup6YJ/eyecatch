# EyeCatch — COCO 多隻貓的輪廓 / 眼睛分割與雙眼距離量測

EyeCatch 從同一張照片辨識多隻貓，分割每隻貓的輪廓與眼睛，並量測每隻貓的雙眼距離，以及任兩隻貓的右眼距離。距離以像素為主。

![兩張多貓照片的量測結果，標出每隻貓的輪廓、左右眼、雙眼距離與兩隻貓的右眼距離](docs/figs/summary_example_mm.jpg)

*圖 1　量測結果範例（COCO val 402473、413395）。彩色輪廓標示每隻貓的分割結果，黃色 + 與洋紅色 + 分別標示右眼和左眼的 mask 質心。IOD 為同一隻貓的雙眼距離，黃色 R–R 線為兩隻貓的右眼距離。距離標籤為「像素 ~ 估計的實際距離」：像素為主要量測結果，實際距離（mm / cm）由 Depth Pro 換算，與 API 相同算法（雙眼距離推算誤差約 ±13%，見 §7.3）。*

## 快速開始

> 需求：Linux、**NVIDIA GPU**（顯示記憶體 ≥ 8 GB，實測約 5 GB）、Docker 與 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)、約 14 GB 磁碟空間（映像約 7.3 GB + 模型 5 GB）。

```bash
git clone https://github.com/xup6YJ/eyecatch.git && cd eyecatch
docker compose up --build
```

看到 `Application startup complete` 後開啟 **<http://localhost:8000/>**，以測試帳號登入（表 1）。第一次啟動會自動下載模型（約 5 GB，需數分鐘）；沒有 GPU 時會顯示錯誤並停止。

**表 1**　測試帳號（可在 `.env` 修改）

| 帳號 | 密碼 |
|---|---|
| `demo` | `eyecatch-demo` |

---

## 1. 專案摘要

**題目**：從 COCO 挑出有兩隻以上動物的圖片，用分割模型框出每隻動物的**輪廓**與**眼睛**，量測每隻的**雙眼距離**（IOD）與任兩隻的**右眼距離**（R–R），並說明模型選擇、評估公式、量測方法與驗證方式。

**做法**：物種選**貓**。流程為 YOLO11 偵測 → SAM 2.1 切輪廓 → ViTPose++-H（動物版）找眼睛 → 判斷這隻能不能量（閘門條件） → SAM 2.1 切眼睛 → 以眼睛 mask 的中心點計算距離。另以單目深度模型 Depth Pro 把像素換算成毫米（估計值）。

**表 2**　主要結果。像素距離以人工標註的眼睛位置為基準，平均絕對百分比誤差（MAPE）越低越好。

| 題目 | 結果 | 驗證方式 |
|---|---|---|
| 框出動物輪廓 | **mask AP 0.71**（COCO 貓）。在 **Open Images 中與 COCO 貓咪大小相近的子集**（貓輪廓佔畫面 < 15%），與 Mask2Former + SAM 2.1 的 mask AP 差異未達顯著。在 Open Images 500 張圖的整體計時中，兩組分別為 **98 和 140 ms/張** | COCO / Open Images 的輪廓 ground truth |
| 眼睛分割與定位 | SAM 2.1 分割眼睛，並以 mask 質心作為眼睛中心 | 圖 1 展示分割結果，量化評估使用人工標註的眼睛中心位置 |
| 每隻貓的雙眼距離 | **MAPE 6.4%** | 以系統判定可量測、且人工確認雙眼皆可見的 12 隻貓計算 |
| 兩隻貓的右眼距離 | **MAPE 1.0%** | 以有人工標註可對照的 4 對貓計算 |
| 毫米換算 | 以 Depth Pro 估計，實驗樣本的雙眼距離中位數為 **38.4 mm** | 以人臉瞳距間接檢查尺度，尚無貓的實測距離可驗證（§7.3） |

最終測試包含 COCO val 的 17 張照片、35 隻貓。系統判定其中 17 隻可量測，人工確認其中 12 隻雙眼皆可見，其餘 5 隻為誤判。

**量測慣例**：
- 單位以**像素**為主，毫米是由照片估計出來的近似值。
- 「左右」是**貓自己的**左右：貓正面朝鏡頭時，牠的右眼在畫面左側。
- 眼睛中心報告兩種定義：SAM 眼睛 mask 的質心（主要結果）與姿態模型的 keypoint（參考），兩者不混用。
- 不能可靠量測的貓（側臉、臉太小、看不到眼睛）標為「不可量測」；API 仍會回傳其數值，但不應採用。

## 2. 技術棧

**表 3**　使用的模型與工具。

| 類別 | 使用 |
|---|---|
| 語言 / 框架 | Python 3.11、PyTorch 2.4.1（CUDA 12.1） |
| 動物偵測與實例分割 | Ultralytics **YOLO11x-seg** [[14]](#參考文獻) |
| 輪廓精修、眼睛分割 | **SAM 2.1-L** [[9]](#參考文獻) |
| 眼睛 / 鼻子定位 | **ViTPose++-H** [[10]](#參考文獻)，AP-10K 動物版輸出頭 [[6]](#參考文獻) |
| 毫米估計 | **Depth Pro** [[18]](#參考文獻)（Apple；從單張照片估計深度與焦距） |
| 評估 | pycocotools、NumPy、SciPy、pandas |
| API / 部署 | FastAPI + Uvicorn（含網頁介面與 Swagger 文件）、Docker、docker compose |
| 只用於比較實驗 | Mask2Former Swin-L [[13]](#參考文獻)、SAM ViT-H [[8]](#參考文獻)、UniDepth v2 [[19]](#參考文獻) |

## 3. 系統架構

![architecture](docs/architecture_6steps.png)

### 3.1 各步驟與參數

```
影像
 │
 ① 偵測：YOLO11x-seg 找出每隻貓的框（信心 ≥ 0.25）
 │
 ② 輪廓：SAM 2.1 以框為提示切出輪廓                       [題 2：輪廓]
 │     └ 與 YOLO 的 mask 差太多（IoU < 0.5）時改用 YOLO 的 mask
 │
 ③ 找眼睛：ViTPose++-H（AP-10K 動物版）點出左眼、右眼、鼻子
 │
 ④ 可量測性閘門（全部通過才量）
 │     ├ 眼睛、鼻子的信心 ≥ 0.5
 │     ├ 雙眼距離 ≥ 20 px（量測下限）
 │     ├ 正面度 ≥ 0.9（側臉不量）
 │     └ 雙眼都在自己的輪廓內（防止點到另一隻貓）
 │
 ⑤ 切眼睛：SAM 2.1 以眼睛點 + 方框為提示，切出眼睛 mask    [題 2：眼睛]
 │
 ⑥ 量測：眼睛中心 = 眼睛 mask 的質心                       [題 3、題 4]
       ├ 每隻的雙眼距離、每兩隻的右眼距離
       └ 依雙眼距離標示可信度（≥ 30 px「高」、20–30 px「中」）
```

**表 4**　各參數的值與依據。「依據」一欄說明這個值是怎麼決定的，細節見對應章節。

| 步驟 | 參數 | 值 | 依據 |
|---|---|---|---|
| ①② | 偵測與輪廓模型 | YOLO11x-seg + SAM 2.1 | 與 Mask2Former + SAM 2.1 相比，在 Open Images 中與 COCO 貓咪大小相近的子集，mask AP 差異未達顯著，整體計時耗時較短（§7.1） |
| ① | 偵測信心門檻 | 0.25 | 在外部貓資料上，F1 位於最佳範圍內（§7.1） |
| ② | 改用 YOLO mask 的門檻 | IoU < 0.5 | mask AP 位於最佳範圍內（§7.1） |
| ③ | 姿態模型 | AP-10K 動物版 | 人體版會把貓的雙眼距離低估 8.5%（§7.2.1） |
| ④ | 信心門檻 | 0.5 | 低於 0.5 的貓，重複量測的結果很不穩定（§7.2.3） |
| ④ | 量測下限 | 雙眼距離 20 px | 文獻只給方向；依 COCO 資料分組實驗決定（§7.2.3） |
| ④ | 正面度門檻 | 0.9 | 以 ground truth 交叉驗證（§7.2.3） |
| ④ | 輪廓內容許半徑 | 0.15 × 雙眼距離 | 與參考 OKS 換算的基準 0.28 比較，結果幾乎相同（§7.2.4） |
| ⑤ | 眼睛方框大小 | 半邊長 0.20 × 雙眼距離 | 以 ground truth 交叉驗證（§7.2.2） |
| ⑤ | 眼睛 mask 選擇 | 含眼睛點、面積 ≤ 1.2 倍方框、取分數最高 | 與依文獻做法比較後，依開發資料調整（§7.2.4） |
| ⑥ | 眼睛中心 | mask 質心 | 比 keypoint 準 37%（§7.2.2） |

## 4. 本地執行（不使用 Docker）

**系統需求**：Linux、NVIDIA GPU（≥ 8 GB；RTX 4090 上約 135 ms/張）、CUDA 12.1 驅動、Python 3.11。沒有 GPU 時程式會顯示錯誤並停止。

```bash
# 1. 取得程式碼
git clone https://github.com/xup6YJ/eyecatch.git && cd eyecatch

# 2. 建立環境
python3.11 -m venv env && source env/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install --no-deps "depth_pro @ https://github.com/apple/ml-depth-pro/archive/9e65e4dbe9568d23c546fcec53302b10445e109e.zip"
cp .env.example .env

# 3. 下載模型（約 5 GB，只需一次）
bash scripts/download_models.sh

# 4. 啟動服務，開啟 http://localhost:8000/
uvicorn api.main:app --host 0.0.0.0 --port 8000

# （選用）批次處理一個資料夾，輸出每隻 / 每對的 CSV 與標註圖
python tools/run_folder.py samples/images outputs/demo
```

**表 5**　環境變數（`.env.example`）。

| 變數 | 預設 | 說明 |
|---|---|---|
| `SPECIES` | `cat` | 目標物種（COCO 類別名） |
| `PIPELINE_VERSION` | `v3.1` | 量測流程版本（最終版本為 v3.1） |
| `REFINE` | `1` | 是否以 SAM 2.1 精修輪廓 |
| `METRIC` | `1` | 是否輸出毫米估計；`0` = 只輸出像素，也不下載 Depth Pro |
| `API_USER` / `API_PASSWORD` / `API_KEY` | `demo` / `eyecatch-demo` / 空 | API 驗證 |
| `MAX_IMAGE_SIDE` | `2048` | API 接受的影像長邊上限（像素）。超過時回傳 HTTP 413 |
| `TOKEN_TTL_SEC` | `28800` | 網頁登入 token 的有效時間（秒），預設 8 小時 |
| `FLIP` | `1` | 批次模式（`pipeline.py --all`）是否同時做左右翻轉一致性檢查；API 改用 `flip_check` 參數 |
| `CUDA_VISIBLE_DEVICES` | `0` | 使用的 GPU |

**表 6**　測試資料 CSV 範例（`samples/csv/`）。

| 檔案 | 內容 |
|---|---|
| [`v3.1_cat_per_animal_sample.csv`](samples/csv/v3.1_cat_per_animal_sample.csv) | 每隻貓：雙眼距離、是否可量測、可信度、眼睛座標 |
| [`v3.1_cat_pairs_sample.csv`](samples/csv/v3.1_cat_pairs_sample.csv) | 每兩隻：右眼距離、可信度 |
| [`samples_per_animal_mm.csv`](samples/csv/samples_per_animal_mm.csv)、[`samples_pairs_mm.csv`](samples/csv/samples_pairs_mm.csv) | 5 張範例圖的輸出（含毫米估計） |

## 5. Docker 部署

映像只包含程式碼與 `samples/`，不含資料集與模型權重。模型放在主機的 `./models`，容器第一次啟動時自動下載。啟動時會先檢查 GPU：沒有 GPU 就停止，不會先下載模型。

**表 7**　常用指令。

| 目的 | 指令 |
|---|---|
| 建置並啟動 | `docker compose up --build` |
| 背景啟動 | `docker compose up -d --build` |
| 查看紀錄 | `docker compose logs -f eyecatch-api` |
| 停止 | `docker compose down` |
| 不用 compose | `docker build -t eyecatch:v3.1 .` 後 `docker run --gpus all -p 8000:8000 -v $PWD/models:/app/models eyecatch:v3.1` |

**表 8**　疑難排解。

| 訊息 | 原因與處理 |
|---|---|
| `錯誤：找不到可用的 NVIDIA GPU` | 主機沒有 GPU，或沒有用 `--gpus all` 啟動 |
| `could not select device driver "nvidia"` | 主機未安裝 NVIDIA Container Toolkit |
| 網頁無法連線 | 服務尚未啟動完成；第一次需等模型下載，之後約 30 秒 |
| 模型下載中斷 | 重新 `docker compose up`，已下載的檔案會略過 |

## 6. API 文件與測試帳號

- **網頁介面** <http://localhost:8000/>：登入 → 上傳照片（或點選兩張範例圖之一）→ 顯示標註圖、每隻的雙眼距離、每兩隻的右眼距離（像素，另附約略毫米）。
- **API 文件（Swagger）** <http://localhost:8000/docs>：按 **Authorize** 以測試帳號（表 1）登入，可直接試用。

![EyeCatch 網頁介面](docs/figs/api_web_ui.png)
*圖 2　網頁介面：登入後上傳照片，左側為所上傳的圖片預測內容，右側表格列出每隻貓的雙眼距離與兩兩右眼距離。*

**表 9**　API 端點。

| 功能 | 方法與路徑 | 回傳 |
|---|---|---|
| 量測 | `POST /v1/measure`（欄位 `image`） | JSON：`摘要` + 完整細節 |
| 視覺化 | `POST /v1/visualize`（欄位 `image`） | 標註好的 JPEG |
| 網頁登入 | `POST /v1/login`（JSON：`username`、`password`） | token（有效 8 小時），之後以 `Authorization: Bearer <token>` 呼叫上述功能；網頁介面使用，不列在 Swagger |
| 服務狀態 | `GET /health` | 不需登入 |

眼睛座標、輪廓座標與像素距離都以 API 解碼後的影像為基準，影像尺寸見量測回應中的 `image.width` 和 `image.height`。上傳限制與網頁、Swagger 上的說明相同：只接受 JPEG / PNG（無法解碼時回傳 HTTP 400），預設影像長邊上限為 2048 px（超過時回傳 HTTP 413）。座標與像素距離以實際上傳的影像尺寸為準，先縮圖會影響輸出結果。

```bash
curl -u demo:eyecatch-demo -F image=@samples/images/000000039769.jpg http://localhost:8000/v1/measure
```

`/v1/measure` 回傳的 `摘要`（節錄；完整回應見 [`samples/json/api_measure_39769.json`](samples/json/api_measure_39769.json)）：

```json
{
  "貓的數量": 2,
  "每隻雙眼距離_px": [{"編號": 0, "可量測": true, "可信度": "中", "質心": 19.8, "keypoint": 21.3}, "..."],
  "兩兩右眼距離_px": [{"配對": "#0 – #1", "兩隻皆可量測": true, "可信度": "中", "質心": 293.6, "keypoint": 294.3}],
  "每隻雙眼距離_mm": [{"編號": 0, "可量測": true, "質心": 26.9, "keypoint": 28.9}, "..."],
  "兩兩右眼距離_mm": [{"配對": "#0 – #1", "兩隻皆可量測": true, "質心": 414.2, "keypoint": 416.2}]
}
```

- `可量測 = true` 表示通過 keypoint 閘門。使用單隻貓的質心距離時，請確認 `可量測 = true` 且 `質心` 有值。使用兩隻貓的右眼質心距離時，請確認 `兩隻皆可量測 = true` 且 `質心` 有值。缺少計算所需的眼睛質心時，該質心距離回傳 `null`。
- `可信度`：雙眼距離 ≥ 30 px 為「高」、20–30 px 為「中」；兩隻的右眼距離取兩隻中較低者。
- 閘門的量測下限與可信度都依 **keypoint** 的雙眼距離判斷，所以質心的雙眼距離可能略低於 20 px（如上例 #0：keypoint 21.3 px、質心 19.8 px）。
- `*_mm`：毫米估計值，雙眼距離推算誤差約 ±13%（§7.3）。

---

## 7. 實驗與結果

依流程順序分成三個實驗（表 10）。每個實驗都先在**開發資料**上比較、選定，最後才在**測試資料**（作者人工標註的 COCO val）上評估一次。

**表 10**　三個主要實驗的總覽。

| 實驗 | 回答的問題 | 開發資料（用來比較、選擇） | 測試 / 驗證 | 結論 |
|---|---|---|---|---|
| A 動物輪廓 | 用什麼模型切出每隻貓？ | Open Images 貓 500 張（主要）、COCO val 羊（參考） | COCO val 貓的輪廓 ground truth | YOLO11x-seg + SAM 2.1 |
| B 眼睛與距離 | 眼睛怎麼找？哪些貓能量？量得多準？ | Animal-Pose 貓 196 隻（眼睛位置 ground truth）、COCO train | COCO val 17 張 35 隻**作者人工標註的 ground truth** | 雙眼距離誤差 6.4%、右眼距離約 1% |
| C 毫米換算 | 像素能不能換成毫米？ | COCO train 的貓與人臉 | 沒有貓的真實距離，只能**間接檢驗** | 使用 Depth Pro，推算誤差約 ±13%（人臉瞳距檢驗的誤差約 ±12%） |

### 7.1 實驗 A：動物輪廓分割

**[題 2、題 5]**

**比較對象**：YOLO11x-seg 與 Mask2Former（兩種偵測器），各自加或不加 SAM 2.1 精修，共 4 種組合。

**資料**：兩個偵測器都以 COCO [[15]](#參考文獻) train 訓練，所以不能用 COCO train 評估。
- **主要資料**：Open Images V7 [[12]](#參考文獻) 的貓 500 張、573 隻（與 COCO 無關，三個模型都沒看過），只取每隻貓都有輪廓 ground truth 的圖，縮到與 COCO 相同的長邊 640 px。
- **參考**：COCO val 的羊（47 張、336 隻，實例數多）。
- **驗證測試**：COCO val 的貓（17 張，為測試資料，只做驗證）。

**表 11**　Open Images 貓 500 張的輪廓分割結果。指標：mask AP（越高越好）、召回率、黏連率（一個預測同時蓋住兩隻貓的比例，越低越好）、每張耗時。

| 設定 | mask AP | 召回率 | 黏連率 | 多隻貓的圖（64 張）mask AP | 每張耗時 |
|---|---|---|---|---|---|
| Mask2Former | 0.888 | **0.969** | 2.6% | 0.684 | 53 ms |
| YOLO11x | 0.838 | 0.913 | 2.8% | 0.621 | **11 ms** |
| **YOLO11x + SAM 2.1（採用）** | 0.867 | 0.913 | **1.5%** | 0.702 | 98 ms |
| Mask2Former + SAM 2.1 | **0.898** | **0.969** | 1.9% | **0.729** | 140 ms |

整體看 Mask2Former 較好，<ins>但 Open Images 的貓多是**寵物特寫**，比 COCO 的貓大得多（表 12），因此依「貓佔畫面的比例」分組比較（表 13）</ins>。

**表 12**　各資料集中貓的大小，比較貓輪廓佔整張畫面的比例。

| 資料集 | 中位數 | 佔畫面 < 5% 的貓 |
|---|---|---|
| Open Images 開發資料 | 41% | 3% |
| COCO val 的貓（測試資料） | 10% | 31% |
| COCO train 的貓（≥ 2 隻同框） | 6% | 44% |

**表 13**　於 Open Images 上依貓的大小分組的 mask AP（越高越好）。

| 貓佔畫面 | 隻數 | Mask2Former | YOLO | **YOLO + SAM 2.1** | Mask2Former + SAM 2.1 |
|---|---|---|---|---|---|
| **< 15%（與 COCO 貓咪大小相近）** | 68 | 0.698 | 0.702 | **0.746** | 0.732 |
| 15–35% | 161 | 0.825 | 0.775 | 0.805 | **0.848** |
| ≥ 35%（特寫） | 344 | **0.954** | 0.897 | 0.922 | 0.948 |

**表 14**　配對比較的 mask AP 差值與 95% 信賴區間（以圖片為單位 bootstrap 2000 次；粗體 = 顯著）。

| 比較 | Open Images 中與 COCO 貓咪大小相近的子集（< 15%，主要依據） | Open Images 全部 | COCO 羊 | COCO 貓 |
|---|---|---|---|---|
| YOLO − Mask2Former | +0.004 [−0.053, +0.063] | **−0.049** [−0.070, −0.031] | **+0.090** [+0.049, +0.124] | +0.045 [−0.043, +0.122] |
| 加上 SAM 2.1 的效果（YOLO） | **+0.043** [+0.026, +0.070] | **+0.029** [+0.019, +0.039] | +0.016 [+0.000, +0.030] | +0.013 [−0.034, +0.068] |
| YOLO + SAM 2.1 − Mask2Former + SAM 2.1 | +0.014 [−0.060, +0.068] | **−0.031** [−0.046, −0.013] | **+0.056** [+0.021, +0.084] | **+0.057** [+0.002, +0.116] |

**表 15**　偵測信心門檻的 precision / recall（YOLO；IoU ≥ 0.5 視為偵測正確）。

| 資料 | 0.15 | **0.25（採用）** | 0.35 | 0.5 |
|---|---|---|---|---|
| COCO val 貓 | .95 / 1.00 | **1.00 / .97** | 1.00 / .91 | 1.00 / .86 |
| COCO val 羊 | .72 / .84 | **.80 / .79** | .85 / .76 | .89 / .72 |
| Open Images 貓 | .96 / .95 | **.98 / .94** | .99 / .93 | .99 / .91 |

![exp A cat Open Images](docs/figs/exp_a_compare_cat_oi.jpg)
*圖 3　Open Images 上模型差異最大的 6 張（第一欄為 ground truth）：全是 YOLO 漏掉的非典型貓（無毛、極近特寫、長毛、仰躺），YOLO 把牠們判成狗或熊。*

![exp A cat](docs/figs/exp_a_compare_cat.jpg)
*圖 4　COCO val 的貓（第一欄為 ground truth）：挑模型差異最大的圖，所以也包含 Mask2Former 較好的例子。*

**結論**：
- 採用 **YOLO11x-seg + SAM 2.1**。主要依據是 **Open Images 中與 COCO 貓咪大小相近的 68 隻貓**（輪廓佔畫面 < 15%）。在這個子集上，YOLO11x-seg + SAM 2.1 的 mask AP 為 0.746，Mask2Former + SAM 2.1 為 0.732，差異未達顯著（表 13、14）。在 Open Images 500 張圖的整體比較中，兩組每張耗時分別為 98 和 140 ms，YOLO11x-seg + SAM 2.1 的黏連率也最低（表 11）。在 COCO 羊上，這組的 mask AP 顯著較高（表 14）。
- SAM 2.1 精修對小貓顯著有幫助（+0.043），預設開啟。
- 若應用以寵物特寫為主（貓佔畫面 > 15%），Mask2Former + SAM 2.1 較好。
- 偵測信心 0.25 在外部貓資料上位於 F1 最佳範圍內（最佳 0.30，差 0.0008）；改成 0.5 會漏掉 14% 的 COCO 貓（表 15）。

### 7.2 實驗 B：眼睛定位與量測

**[題 2、題 3、題 4、題 5、題 6]**

量測流程：找眼睛的點（7.2.1）→ 切出眼睛、取中心（7.2.2）→ 判斷能不能量（7.2.3）→ 參數的決定方式（7.2.4）→ 最終測試（7.2.5）。

**COCO 沒有眼睛位置的標註**，所以需要額外進行人工標註來進行 ground truth 驗證：

**表 16**　實驗 B 使用的資料。

| 資料 | 用途 | 說明 |
|---|---|---|
| Animal-Pose 貓 196 隻 [[11]](#參考文獻) | 開發資料：比較模型、選參數 | 有左右眼座標的 ground truth；已確認與姿態模型的訓練資料沒有重複的圖 |
| COCO train 貓（495 張） | 開發資料：真實 COCO 照片 | 沒有眼睛標註；用「翻轉一致性」（7.2.3）檢查量測穩不穩定 |
| COCO val 貓（17 張、35 隻） | **測試資料** | 作者**人工標註**眼睛位置（標註時看不到模型預測），只用來評估 |

#### 7.2.1 姿態模型：用哪個模型找眼睛的點？

ViTPose++ 有在人類照片上訓練的人體版，和在動物照片上訓練的 AP-10K 動物版。

**表 17**　兩種姿態模型在 Animal-Pose 貓 196 隻上的比較。NME 為點的誤差（以雙眼距離為單位）；IOD 偏差與 MAPE 為雙眼距離的平均偏差與平均誤差，都是越接近 0 越好。

| 指標 | 人體版 | **動物版 AP-10K（採用）** |
|---|---|---|
| 眼睛點的誤差（NME） | **0.081** | 0.097 |
| 雙眼距離的平均偏差 | −8.5%（偏短） | **+2.0%** |
| 雙眼距離的平均誤差（MAPE） | 9.0% | **5.1%** |

人體版的點略為精準，但會把兩眼一起往臉中間拉，**雙眼距離固定偏短**（人體版偏短 8.5%），我們要量的是動物的眼睛距離，所以採用動物版。

#### 7.2.2 眼睛分割：方框大小與 SAM 版本

每隻眼睛給 SAM 兩個提示：一個點（姿態模型預測的眼睛位置 $`p`$），和一個以 $`p`$ 為中心的正方形方框：

```math
r = \max\left(3\,\text{px},\; h \cdot \text{IOD}_{\text{pred}}\right),\qquad
\text{box} = \left[\,p_x - r,\; p_y - r,\; p_x + r,\; p_y + r\,\right]
```

$`h`$ 是方框半邊長相對於雙眼距離的比例，太大會切到整個眼周，太小會切不出完整的眼球。SAM 對每個提示輸出 3 個候選 mask，選擇方式見 7.2.4。眼睛中心取 mask $`M`$ 的質心如下：

```math
c = \frac{1}{|M|} \sum_{(x,\,y) \in M} (x,\, y)
```

**表 18**　方框大小 $`h`$ 與 SAM 版本的比較（Animal-Pose 貓 196 隻）。成功率越高越好；NME、MAPE 越低越好；PCK@0.1 為點誤差在 0.1 倍雙眼距離內的比例，越高越好。

| $`h`$ | 設定 | 成功率 | NME | PCK@0.1 | 雙眼距離 MAPE |
|---|---|---|---|---|---|
| — | keypoint（不切眼睛） | 100% | 0.097 | 62.8% | 5.1% |
| 0.10 | SAM 2.1 | 82.1% | 0.080 | 73.9% | 5.0% |
| 0.15 | SAM 2.1 | 99.5% | 0.067 | 82.6% | 5.2% |
| **0.20** | **SAM 2.1（採用）** | **100%** | 0.061 | **88.0%** | 4.9% |
| 0.20 | SAM ViT-H | 98.5% | **0.060** | 87.0% | 4.8% |
| 0.25 | SAM 2.1 | 100% | 0.063 | 87.0% | 5.0% |
| 0.30 | SAM 2.1 | 100% | 0.066 | 84.4% | 4.9% |

成功率是在人工標註雙眼可見的樣本中，兩眼都取得預測中心的比例。SAM 各列須兩眼都取得可用的 mask 質心才算成功，keypoint 基準直接使用預測點。表內的 NME、PCK 和 MAPE 均以各設定的成功樣本計算。

![exp B cat](docs/figs/exp_b_eye_compare_cat.jpg)
*圖 5　Animal-Pose 貓的眼睛定位（第一欄為 ground truth；固定亂數種子抽 8 隻）：SAM 質心比 keypoint 更接近 ground truth。*

**結論**：
- 採用 **SAM 2.1、$`h`$ = 0.20**。以交叉驗證（2-fold，重複 50 次）在未參與選擇的一半資料上，**眼睛位置誤差比 keypoint 低 37%**（NME 0.062 vs 0.097），配對差 −0.037 [−0.042, −0.032]。交叉驗證計算誤差時，若分割未能取得雙眼質心，該樣本改用 keypoint 計算。
- SAM ViT-H 準確度相同，但成功率較低、<ins>慢 2.9 倍（241 vs 83 ms）</ins>。
- 同一隻貓的雙眼距離，SAM 質心與 keypoint 差異不顯著；跨兩隻貓的右眼距離，質心較準 → **以質心為主要報告值**。

#### 7.2.3 可量測性閘門：哪些貓不能量？

貓側臉、太遠或被擋住時，模型仍會「猜」出看不到的眼睛，而且給高信心分數，所以要先判斷這隻能不能量。

**表 19**　閘門的 5 個條件（第一列含眼睛、鼻子兩個信心條件），以及各條件在 COCO train（1111 隻）擋下的貓數（一隻可能被多個條件擋下）。

| 條件 | 擋什麼 | 擋下 |
|---|---|---|
| 眼睛、鼻子的信心 ≥ 0.5 | 找不到眼睛或臉 | 175 / 134 隻 |
| 雙眼距離（keypoint）≥ 20 px | 臉太小 | 657 隻 |
| 正面度 ≥ 0.9 | 側臉 | 414 隻 |
| 雙眼都在自己的輪廓內 | 眼睛點到後面另一隻貓的臉上 | 64 隻 |

**正面度**：側臉時雙眼距離會變短（頭轉 30° 約短 13%），量得再準也無法和正臉比較。以臉部特徵點（眼、鼻）的幾何關係估計臉的朝向，是頭部姿態估計的一類方法（近年綜述見 [[16]](#參考文獻)[[17]](#參考文獻)）；人臉影像標準也要求正面（左右轉動約 ±5° 內）[[1]](#參考文獻)。定義為：

```math
\text{正面度} = \frac{\text{IOD}}{\tfrac{1}{2}\left(\lVert L - N \rVert + \lVert R - N \rVert\right)}
```

$`L, R, N`$ 為左眼、右眼、鼻子。門檻 0.9 以交叉驗證選出（在側臉多的羊上；貓 98% 是正臉，0.9 與貓的最佳值 0.7 只差 196 隻中的 2 隻）。

**量測下限（雙眼距離 ≥ 20 px）**：文獻只給方向，沒有針對動物眼睛的門檻（表 20），所以用資料決定。

**表 20**　關於影像解析度的文獻。

| 文獻 | 內容 | 對本專案的意義 |
|---|---|---|
| ISO/IEC 19794-5 / 39794-5 [[1]](#參考文獻) | 人臉影像要求雙眼距離 ≥ 90 px | 用於人臉辨識，要求比「找眼睛位置」高得多 |
| Peepers & Pixels [[2]](#參考文獻) | 雙眼距離 ≤ 10 px 時，人類辨識人臉接近亂猜 | 10 px 附近資訊嚴重不足 |
| 低品質人臉綜述 [[3]](#參考文獻)、S2LD [[4]](#參考文獻) | 臉小於約 32×32 px 時關鍵點偵測明顯變差 | 崩壞發生在「十幾 px」 |

**實驗方法（翻轉一致性）**　將同一張照片左右翻轉後重新推論，再把預測座標轉回原圖，依翻轉關係對應左右眼。比較兩次推論的左右眼對應是否一致，以及雙眼距離變動多少。這項測試衡量翻轉前後的穩定性，可以直接用在沒有眼睛人工標註的 COCO train 照片上。即使兩次結果一致，仍可能在兩次推論中都把左右眼判反。

**表 21**　COCO train 中通過閘門的貓，依 keypoint 雙眼距離分組，以質心計算翻轉一致性。左右眼不一致率與雙眼距離差異均越低越好，括號為 95% 信賴區間。

| 雙眼距離 | 隻數 | 翻轉前後左右眼不一致率 | 翻轉後雙眼距離的差異（中位數） |
|---|---|---|---|
| 10–15 px | 84 | 11–15% | 7–8% |
| 15–18 px | 51 | 12.2% [4.1, 22.4] | 6.5% |
| 18–20 px | 22 | 9.1% [0.0, 22.7] | 3.7% |
| **20–25 px** | 80 | **5.1%** [1.3, 10.3] | 4.1% |
| 25–30 px | 65 | 3.1% [0.0, 7.7] | 2.3% |
| ≥ 30 px | 223 | 0.0% | 2.1% |

在表 21 的實驗設定下，keypoint 雙眼距離低於 20 px 的各組，翻轉前後左右眼不一致率約為 9–15%，20–25 px 組為 5.1%。這個趨勢支持將 **20 px 設為量測下限**。為了納入小臉樣本，這次實驗將量測下限放寬到 10 px，也放寬了眼睛 mask 面積上限與輪廓容許範圍。表 21 的數字反映這套實驗設定下的翻轉一致性，表 22 則列出最終設定的結果。

對於通過閘門的貓，依 keypoint 雙眼距離分為「高」與「中」兩級可信度。表 22 列出兩組各自的翻轉一致性。

**表 22**　可信度分級（最終版本在 COCO train 上通過閘門的 365 隻：高 221 隻、中 144 隻；以質心計算的翻轉一致性，越低越好）。

| 可信度 | 雙眼距離（keypoint） | 翻轉前後左右眼不一致率 | 翻轉後雙眼距離差異（中位數） |
|---|---|---|---|
| 高 | ≥ 30 px | 0.5% | 2.1% |
| 中 | 20–30 px | 2.2% | 3.2% |

**閘門的效果**：COCO train 中通過閘門的 365 隻，翻轉後雙眼距離差異中位數為 2.5%；沒通過的 746 隻為 12.4%，顯示<ins>閘門可以擋下多數拍攝不穩定的圖像</ins>。

#### 7.2.4 參數的決定：以文獻為基準，依開發資料調整

兩個參數都以文獻為參考建立比較基準，再依開發資料決定採用的設定。眼睛 mask 選擇採用 SAM 的候選評分方式作為基準，輪廓內容許半徑則參考 OKS 公式換算。

**表 23**　兩個參數的依文獻做法與依開發資料調整的做法。

| 參數 | 依文獻做法（baseline） | 依開發資料調整（採用） |
|---|---|---|
| 眼睛 mask 的選擇 | SAM 的標準做法：3 個候選中取預測分數最高者 [[8]](#參考文獻) | 只保留「包含眼睛點、面積 ≤ 1.2 倍方框」的候選，再取分數最高 |
| 輪廓內容許半徑 | 0.28 × 雙眼距離，參考 COCO / AP-10K 的 OKS 推導 [[5]](#參考文獻)[[6]](#參考文獻)[[7]](#參考文獻) | 0.15 × 雙眼距離 |

**輪廓內容許半徑的比較基準**　COCO 評估將各標註點的相似度彙整成整體 OKS，AP-10K 的眼睛參數為 $`\sigma = 0.025`$ [[5]](#參考文獻)[[7]](#參考文獻)。以下用單眼的相似度 $`KS`$ 換算偏移距離，$`s`$ 為輪廓面積的平方根。

```math
KS = \exp\left(-\frac{d^2}{2\,s^2\,\kappa^2}\right),\qquad \kappa = 2\sigma,\quad s = \sqrt{\text{物件面積}}
```

本專案在單眼取 $`KS = 0.5`$，得 $`d = \kappa\, s \sqrt{2 \ln 2} \approx 0.059\, s`$。以 v3.1 在 COCO train 中通過閘門且納入分析的 365 隻貓計算，輪廓面積平方根除以 keypoint 雙眼距離的中位數為 4.71。兩者相乘約為 0.278，取 **0.28 × 雙眼距離**作為比較基準。

**發現的問題**：以文獻做法在 COCO 上執行時，有 18.7% 的眼睛選到的 mask，比依開發資料調整的做法大 1.5 倍以上。在臉很小的貓上，分數最高的候選常**同時蓋住兩隻眼睛**（圖 6），兩個中心往中間靠，雙眼距離被低估。

![v3.1 vs v3.2 失敗案例](docs/figs/version_compare_fail.jpg)
*圖 6　依文獻做法誤差大幅升高的 3 隻貓（都是沒通過閘門的小臉）。左：ground truth；中：依開發資料調整（圖中標為 v3.1）；右：依文獻做法（圖中標為 v3.2）。輪廓為眼睛 mask，× 為中心，綠色 + 為 ground truth 位置。*

**表 24**　圖 6 三隻貓的雙眼距離誤差（越低越好）。

| 貓（COCO val） | ground truth 雙眼距離 | 依開發資料調整 | 依文獻做法 |
|---|---|---|---|
| 117374 | 5.5 px | 13.3% | 29.3% |
| 375493 | 4.3 px | 0.2% | 66.5% |
| 398810 | 18.1 px | 3.4% | 11.1% |

**假設與調整**：方框是依雙眼距離設定的，大小約等於一隻眼睛；比方框大很多的候選不可能只是一隻眼睛。因此只保留面積 ≤ 1.2 倍方框、且包含眼睛點的候選。容許半徑方面，0.15 與 0.28 只影響約 460 隻中的 3 隻，結果幾乎相同。

**驗證**：兩種做法（依開發資料調整、依文獻做法）各組成一個完整版本，以同一批貓做配對比較（判定準則在計算信賴區間前寫定）。

**表 25**　依開發資料與文獻進行參數調整之比較。

| 指標（誤差與不一致率越低越好） | 評估資料 | 依開發資料調整（採用） | 依文獻做法 | 差值 [95% CI]（百分點） |
|---|---|---|---|---|
| 雙眼距離誤差 MAPE：通過閘門的貓 | COCO val 最終測試，12 隻 | 6.4% | 6.1% | −0.3 [−0.9, +0.3] |
| 雙眼距離誤差 MAPE：所有雙眼可見的貓（不經閘門） | COCO val 最終測試，17 隻（雙眼可見 18 隻中 1 隻未被偵測） | **5.8%** | 10.9% | +5.0 [−0.3, +14.7] |
| 翻轉前後左右眼不一致率 | COCO train，351 隻 | **1.1%** | 2.0% | +0.9 [−0.3, +2.2] |
| 可量測的貓 / 右眼距離配對數（僅描述） | COCO train + val | 382 / 96 | 385 / 99 | — |

- **兩個版本只差表 23 的兩個參數**，其餘完全相同。
- **差值** = 依文獻做法 − 依開發資料調整；正值表示依文獻做法較差。95% 信賴區間以圖片為單位做配對 bootstrap；區間包含 0 表示差異不顯著。
- 兩個版本比較的是**同一批貓**（配對比較），判定準則在計算信賴區間前寫定。

**版本選擇**　依文獻做法在通過閘門的樣本中，雙眼距離 MAPE 略低。依開發資料調整的版本，在不經閘門的樣本中雙眼距離 MAPE 較低，翻轉前後左右眼不一致率也較低。三項差值的 95% 信賴區間均包含 0。最終採用依開發資料調整的版本，主要考量是它能降低小臉照片中一個 mask 同時蓋住兩眼的風險。

**其他參數的檢查**：其餘參數也都在開發資料上檢查過，目前值都位於最佳範圍內。

**表 26**　其他參數的系統性檢查。「最佳範圍內」指與最佳值的差異不顯著（信賴區間包含 0）。

| 參數 | 值 | 檢查方式 | 結果 |
|---|---|---|---|
| 眼睛方框大小 | 0.20 × 雙眼距離 | Animal-Pose 交叉驗證（K = 2、4、5、10、留一，結果相同） | 最佳 |
| 正面度門檻 | 0.9 | 交叉驗證 | 最佳範圍內 |
| 眼睛 / 鼻子信心 | 0.5 | COCO train 翻轉一致性 | 低於 0.5 的貓，翻轉後雙眼距離差異 26–49%；0.6 以上降到 6% |
| 偵測信心 | 0.25 | Open Images F1 | 最佳範圍內 |
| 改用 YOLO mask 的門檻 | IoU < 0.5 | mask AP | 最佳範圍內 |

#### 7.2.5 最終測試（COCO val 人工標註 ground truth）

**資料**：COCO val 中有 ≥ 2 隻貓的 17 張、35 隻。作者以專用標註工具**人工標註**每隻貓的左右眼位置：標註時只看得到原圖與該貓的放大圖，看不到任何模型預測。ground truth 的組成：雙眼可見 18 隻、單眼可見 6 隻、雙眼都看不到 5 隻、臉看不到 6 隻。

**配對方式**　對每張照片的預測輪廓與 COCO 標註輪廓計算 mask IoU，使用匈牙利演算法進行一對一配對。配對的 mask IoU 達 0.5 才計為成功偵測，再使用同一隻貓的人工眼睛標註計算定位與距離誤差。

**凍結**：開始標註測試資料之前，先把程式碼與所有參數固定，再進行測試，此一目的是讓測試資料只用來「評估」，而不是用來「調整」，結果才不會被高估。

**表 27**　最終測試的眼睛定位與距離誤差（通過閘門、且 ground truth 中雙眼都可見的 12 隻）。NME、MAPE 越低越好；PCK 越高越好；括號為 95% 信賴區間（以圖片為單位 bootstrap）。

| 指標 | keypoint | **SAM 質心（採用）** |
|---|---|---|
| 正規化眼睛位置誤差（中位數） | 0.125 | **0.054** |
| 正規化眼睛位置誤差（平均值，即 NME） | 0.613 [0.117, 1.861] | **0.558** [0.063, 1.784] |
| 點誤差在 0.1 / 0.2 倍雙眼距離內的比例（PCK） | 29.2% / 79.2% | **62.5% / 83.3%** |
| 相對人工標註的左右眼錯置率 | 0% | 0% |
| 雙眼距離：平均偏差 / 平均誤差（MAPE） | +5.0% / 7.3% [4.5, 11.2] | **+1.7% / 6.4%** [4.1, 9.1] |
| 雙眼距離的一致性界限（Bland–Altman） | +2.2 ± 5.7 px | **+0.4 ± 6.3 px** |
| 右眼距離 MAPE（兩隻都通過閘門，4 對） | 1.9% [0.4, 4.0] | **1.0%** [0.2, 1.8] |

中位數反映典型的眼睛位置誤差，平均值也會受到少數大誤差影響。

![最終測試：ground truth vs pipeline](docs/figs/final_test_gt_vs_pred.jpg)
*圖 7　最終測試（左：人工標註 ground truth；右：pipeline 的 SAM 質心）。圖上標出雙眼距離（IOD）與右眼距離（R-R），單位為像素；同一隻貓在兩欄用同一個代號與顏色，右欄另標可信度。前 4 列為成功案例，後 2 列為失敗案例。*

**結論與失敗案例分析**：
1. **SAM 質心的眼睛定位誤差中位數較低**（0.054 vs 0.125），平均誤差的差距較小（0.558 vs 0.613）。
2. **驗證結果**：雙眼距離誤差（MAPE）約 6%；右眼距離約 1%，兩隻貓相距數百像素，單眼數像素的誤差相對較小。
3. **閘門誤放 5 隻，其中 4 隻是閉眼睡覺的貓**：通過閘門的 17 隻中，有 5 隻在 ground truth 中並非雙眼都可見。姿態模型仍能定位閉著的眼瞼，我們所設的閘門條件無法過濾此類圖片。
4. **一隻歸屬錯誤**（圖 7 第 5 列）：YOLO 把重疊的白貓和黑貓合成一個偵測，眼睛點在黑貓上，輪廓卻配對到白貓。
5. **改進方向**（需要新的開發資料，不能用測試資料調）：判斷眼睛是否睜開；在同一個偵測框內出現第二張臉時拆分偵測。

### 7.3 實驗 C：毫米換算（深度估計）

**[題 5、題 6]**

**問題**：單張照片沒有尺度，且換成毫米需要每隻貓的深度 $`Z`$ 與相機焦距 $`f`$，但 <ins>COCO 照片沒有焦距資訊，也找不到「真實的貓 + 實際距離」的公開資料集</ins>。因此改用**能從單張照片同時估計深度與焦距**的模型，並以**間接方式**檢驗，因此毫米只是估計值，結果仍主要以像素呈現。

**換算方法**：雙眼共用一個頭部深度（雙眼中點附近、在該貓輪廓內的深度中位數）：

```math
\text{IOD}_{\text{mm}} = \text{IOD}_{\text{px}} \cdot \frac{Z}{f}
```

右眼距離則把兩隻貓的右眼各自以自己的深度反投影成 3D 點再算距離（公式見 §8.1）。

**表 28**　候選深度模型，兩者都能從單張照片估計深度與焦距。

| 模型 | 架構 | 授權 |
|---|---|---|
| **Depth Pro**（Apple, 2025）[[18]](#參考文獻) | 多尺度 ViT + 焦距估計 | 權重限研究用途 |
| UniDepth v2（ETH, 2026）[[19]](#參考文獻) | ViT-L + 相機射線模組 | CC BY-NC 4.0 |

**表 29**　檢驗設計（通過條件在看結果前寫定）。只用 COCO train；測試資料不參與選擇。

| 檢驗 | 資料 | 回答的問題 | 通過條件 |
|---|---|---|---|
| T1 相對深度 | 同一張圖的兩隻貓，89 對 | 深度能否修正遠近造成的大小差異？（同一張圖焦距相同，與焦距無關） | 迴歸斜率在 [−1.3, −0.7]，且換算後兩貓差異縮小 |
| T2 一致性 | 可量測的貓 362 隻 | 換算後各隻貓的雙眼距離是否集中？ | 越集中越好（輔助） |
| 人類瞳距當尺 | 693 張正面人臉（COCO 的人眼 ground truth） | 毫米的**絕對尺度**對不對？成人瞳距約 63 mm [[20]](#參考文獻) | 最正面四分之一的中位數在 63 mm ± 10% |

T1 假設同一張照片中兩隻貓的真實雙眼距離大致相近。在這個前提下，照片上的雙眼像素距離與深度成反比，因此在對數尺度上比較兩貓的距離比與深度比時，預期迴歸斜率接近 −1。T2 比較毫米換算後的雙眼距離是否更集中。若模型傾向把不同體型的貓估成相似大小，換算結果也可能更集中。兩項結果都用於檢查估計是否合理，個別貓的距離準確度仍需透過實測驗證。

**表 30**　T1 相對深度（89 對）。斜率理想為 −1；兩貓差異為換算前後 $`|\log(\text{比值})|`$ 的中位數，越小越好。

| 模型 | 斜率 [95% CI] | 兩貓差異：像素 → 毫米 | 通過 |
|---|---|---|---|
| Depth Pro | **−0.92** [−1.10, −0.70] | 0.209 → 0.154 | ✅ |
| UniDepth v2 | −0.79 [−0.94, −0.60] | 0.209 → 0.135 | ✅ |

**表 31**　T2 換算後的貓雙眼距離（362 隻）。離散度為 log 值的穩健標準差，越小越集中。

| | 雙眼距離中位數（5–95%） | 離散度 |
|---|---|---|
| 像素（參考） | — | 0.454 |
| **Depth Pro** | **38.4 mm**（26.6–54.6） | **0.185** |
| UniDepth v2 | 57.3 mm（36.4–113.7） | 0.298 |

兩個模型的絕對尺度相差 1.5 倍：UniDepth 估的深度約多 25%、焦距約少 19%，兩者疊加。只靠 T1、T2 無法判斷哪個對，所以加做人類瞳距檢驗。

**表 32**　人類瞳距當尺（693 張人臉；依正面程度分四組）。數值為估出的瞳距中位數，括號為與 63 mm 的比值（越接近 1 越好）。

| 正面程度 | Depth Pro | UniDepth v2 |
|---|---|---|
| 第 1 組（最不正面） | 61.4 mm（×0.97） | 67.5 mm（×1.07） |
| 第 2 組 | 61.4 mm（×0.97） | 70.4 mm（×1.12） |
| 第 3 組 | 62.7 mm（×0.99） | 72.0 mm（×1.14） |
| **第 4 組（最正面，主要指標）** | **60.9 mm**（×0.97）✅ | 71.7 mm（×1.14）❌ |
| 人臉樣本推估的尺度變動 | **±12%** | ±28% |

尺度檢查以人工標註的眼睛座標換算瞳距，再與成人參考瞳距 63 mm 比較。尺度變動取自正面程度最高的四分之一樣本。先計算估計瞳距在對數尺度上的穩健標準差，再從其平方扣除假設的人群瞳距變異（對數標準差約 6%）的平方，開根號後換算為百分比。

![depth compare human](docs/figs/depth_compare_human.jpg)
*圖 8　人臉瞳距檢驗（第一欄為 COCO 的人眼 ground truth；固定亂數種子從最正面的一組抽 4 張）。深度以亮 = 近顯示，同一列共用色階；框內為估出的瞳距與相對 63 mm 的比值。*

![depth compare cat](docs/figs/depth_compare_cat.jpg)
*圖 9　貓的深度估計（貓沒有深度的真實值；固定亂數種子抽 4 張有 ≥ 2 隻可量測貓的圖）。框內為各貓的雙眼距離（毫米）、深度、焦距與兩隻的右眼距離。第 1 列兩模型焦距相近但深度差約 1.7 倍；第 3 列深度相同但焦距差 1.26 倍。*

![rr mm success cases](docs/figs/rr_mm_success_cases.jpg)
*圖 10　以圖 7 的 4 個成功案例進行實際距離估測。左欄：右眼距離的像素值（ground truth vs 預測）與像素誤差；中欄：Depth Pro（採用）；右欄：UniDepth v2，底圖為深度圖（亮 = 近）。點 A、B 為兩隻貓的右眼，黃線為右眼距離；框內為估出的右眼距離（cm）、兩隻貓各自的深度，以及兩者的深度差 Δ（前後相差多少，不是 A、B 的距離）。貓沒有真實距離可對照，距離值為估計值。*

- **像素距離很準**：4 個案例的右眼距離像素誤差只有 0.1–2.3%。
- **畫面上的距離不等於實際距離**：402473（第一列）、551815（第三列） 圖中的兩隻貓深度幾乎相同（差 1–2 cm），毫米值大致與像素成比例；413395（第二列）、555705（第四列） 的兩隻貓依深度估計前後相差 32–38 cm，估出的實際距離遠大於畫面上看起來的距離（555705 畫面上只有 112 px，估計約 33 cm）。所以右眼距離必須把兩隻貓各自反投影成 3D 才能換算。
- **毫米值取決於深度模型**：兩個模型對同一對貓的估計相差約 1.4–2.2 倍，主要來自整體尺度與焦距（表 31、32），所以右眼距離的毫米值不確定度比雙眼距離更大，且沒有直接驗證。

**結論**：
- **採用 Depth Pro**。兩個模型都通過 T1，Depth Pro 的斜率較接近 −1，UniDepth 換算後的兩貓差異縮小較多。T2 中 Depth Pro 的結果較集中。選擇 Depth Pro 的主要依據是人臉瞳距的中位數接近 63 mm（低約 3%），落在表 29 的通過範圍。UniDepth 的中位數比參考值高約 14%。
- **貓的雙眼距離毫米值推算誤差約 ±13%**。這個推算假設人臉樣本估出的尺度變動（表 32，約 0.12）可近似用於貓的照片。像素雙眼距離的 MAPE（表 27，6.4%）以 0.06 近似為標準差，再假設兩項誤差彼此獨立，以平方和開根號合併。貓的實際量測誤差仍需以實測距離驗證。

```math
\sigma_{\text{rel}} \approx \sqrt{\sigma_{\text{scale}}^2 + \sigma_{\text{px}}^2} = \sqrt{0.12^2 + 0.06^2} \approx 0.13
```

- **不做校正**：人臉上的 ×0.97（95% 信賴區間 ×0.95–0.99）是在人臉上量到的偏差，沒有證據顯示貓也有相同的偏差，所以沒有套用到貓；人臉只用來檢查 Depth Pro 的尺度。

**最終結果**：最終版本（v3.1 + Depth Pro）的完整輸出範例，畫法與圖 1 相同（圖 11）。

<p align="center"><img src="docs/figs/final_result_551815_mm.jpg" width="560" alt="最終結果：像素距離與估計的實際距離"></p>

*圖 11　最終結果範例（COCO val 551815，最終測試的成功案例之一）。彩色輪廓標示每隻貓的分割結果，黃色 + 與洋紅色 + 分別標示右眼和左眼的 mask 質心；IOD 為同一隻貓的雙眼距離，黃色 R–R 線為兩隻貓的右眼距離。距離標籤為「像素 ~ 估計的實際距離」：像素為主要量測結果，實際距離（mm / cm）由 Depth Pro 換算（雙眼距離推算誤差約 ±13%；右眼距離另含兩隻的相對深度誤差，未直接驗證）。A、B 標籤為可信度。*

---

## 8. 量測方法、評估指標與驗證

### 8.1 量測方法與公式

**[題 3、題 4、題 6]**　$`L_i, R_i`$ 為第 $`i`$ 隻貓的左、右眼中心（SAM 質心），$`N_i`$ 為鼻子。

```math
\text{IOD}_i = \lVert L_i - R_i \rVert_2
\qquad\qquad
\text{R–R}_{ij} = \lVert R_i - R_j \rVert_2 \quad \text{（}i < j\text{，兩隻都通過閘門）}
```

```math
\text{正面度}_i = \frac{\text{IOD}_i}{\tfrac{1}{2}\left(\lVert L_i - N_i \rVert + \lVert R_i - N_i \rVert\right)}
\qquad\qquad
\sigma_{\text{R–R}} \approx \sqrt{2}\,\sigma_{\text{1D}} \quad \text{（兩隻的誤差獨立時）}
```

毫米換算（$`D`$ 為深度圖、$`f`$ 為焦距、$`(c_x, c_y)`$ 為影像中心）：

```math
Z_i = \mathrm{median}\left\{ D(x, y) : \left\lVert (x, y) - \tfrac{L_i + R_i}{2} \right\rVert \le 0.5\,\text{IOD}_i,\ (x, y) \in \text{輪廓}_i \right\}
```

```math
\text{IOD}_{\text{mm}} = \text{IOD}_{\text{px}} \cdot \frac{Z_i}{f},
\qquad
P(u, v, Z) = \left( \frac{(u - c_x) Z}{f},\ \frac{(v - c_y) Z}{f},\ Z \right),
\qquad
\text{R–R}_{\text{mm}} = \left\lVert P(R_i, Z_i) - P(R_j, Z_j) \right\rVert_2
```

### 8.2 評估指標公式

**[題 5]**　$`P`$、$`G`$ 為預測與 ground truth；$`p`$、$`g`$ 為預測與 ground truth 的眼睛位置。

**表 33**　評估指標。

| 指標 | 公式 | 意義 |
|---|---|---|
| mask IoU | $`\lvert P \cap G \rvert \,/\, \lvert P \cup G \rvert`$ | 輪廓重疊程度 |
| mask AP | IoU 門檻 $`0.50{:}0.05{:}0.95`$ 下，precision–recall 曲線面積的平均（COCO 標準） | 輪廓分割的整體品質 |
| 黏連率 | 同時蓋住 ≥ 2 隻貓（各 > 20% 面積）的預測比例 | 「一隻」是否真的只有一隻 |
| NME | $`\mathrm{mean}\left( \lVert p - g \rVert_2 \,/\, \text{IOD}_{\text{gt}} \right)`$ | 眼睛位置誤差（以雙眼距離為單位） |
| PCK@t | $`\mathrm{mean}\left( \lVert p - g \rVert_2 \le t \cdot \text{IOD}_{\text{gt}} \right)`$ | 位置誤差在容許範圍內的比例 |
| MAPE | $`\mathrm{mean}\left( \lvert \text{IOD}_{\text{pred}} - \text{IOD}_{\text{gt}} \rvert \,/\, \text{IOD}_{\text{gt}} \right)`$ | 距離的平均相對誤差 |
| Bland–Altman | $`\bar{d} \pm 1.96\, \mathrm{SD}(d)`$，$`d = \text{pred} - \text{GT}`$ | 距離誤差的範圍（像素） |
| 95% 信賴區間 | 以圖片為單位的配對 bootstrap 2000 次，取 2.5 / 97.5 百分位 | 差異是否顯著 |

### 8.3 資料與驗證

**[題 6]**

**表 34**　資料與驗證。

| 層次 | 資料 | 回答的問題 |
|---|---|---|
| Segmentation 輪廓準確度 | COCO / Open Images 輪廓 ground truth | 選模型 |
| Metrology | Animal-Pose 貓（眼睛位置 ground truth） | 選模型、選參數 |
| Metrology | COCO 照片左右翻轉 | 同一隻貓量兩次是否一致 |
| **最終測試** | COCO val set 人工標註之 ground truth | 測試開發框架在真實 COCO 照片上模型預測與手動標註的距離誤差 |
| 毫米：相對深度 | COCO train set 同一張圖的兩隻貓 | 深度能否修正遠近差異 |
| 毫米：絕對尺度 | COCO train set 的人眼 ground truth | 毫米尺度是否正確 |

## 9. 已知限制

1. **拼貼、鏡子倒影、畫作上的貓**：這些圖的貓不在同一個真實場景，右眼距離沒有意義，而且所有自動檢查都會通過。量測資料中人工排除了 21 張；對新照片使用 API 時，需自行確認。
2. **測試資料小**：17 張、35 隻；右眼距離只有 4 對，只能當佐證。標註由一人完成，無法估計標註本身的誤差。
3. **閉眼的貓**：閘門無法辨識閉眼睡覺的貓（測試中通過閘門的 17 隻有 5 隻誤放，其中 4 隻是閉眼）。
4. **重疊的貓可能被合成一個偵測**，眼睛被算給錯的那隻。
5. **非典型外觀的貓可能被漏掉**：無毛貓、長毛貓、仰躺的貓可能被 YOLO 判成其他動物。
6. **側臉**：正面度只用一個比值判斷，對 3/4 側臉的分辨力有限。
7. **毫米是估計值**：沒有貓的真實距離；深度模型可能利用「一般貓的大小」推深度，幼貓或大型品種可能被推向一般大小。需要精確毫米值時，應在照片中放入已知尺寸的參照物。
8. **特定物種的設定**：眼睛方框大小（貓 0.20）依物種而定，換物種需重新決定。
9. **寵物特寫**：貓佔畫面 > 15% 時，Mask2Former 的輪廓較好。

## 10. 結論與構思整理

本專案完成題目要求的所有內容，並進一步進行毫米估測：
- 從 COCO 挑出有多隻貓的圖片
- 分割每隻貓的輪廓與眼睛
- 量測每隻的雙眼距離與任兩隻的右眼距離
- 並說明模型、公式與驗證方式
- 結果：在作者人工標註的 COCO val 測試資料上（17 張、35 隻），雙眼距離誤差 **6.4%**（MAPE），右眼距離約 **1%**（共 4 對資料），貓咪雙眼距離毫米推算誤差約 **±13%**（依 Depth Pro 在人臉上的誤差約 ±12% 推算）。

**構思與亮點**：

1. **公平的驗證是核心**：<ins>有些模型本來就訓練在 COCO 上</ins>，所以引入外部資料集 Open Images 來選分割與輪廓模型；<ins>COCO 沒有眼睛位置的 ground truth</ins>，所以藉由外部資料集 Animal-Pose 選眼睛的模型與參數，最後由**作者在 COCO val 上人工標註作最終測試**。標註前先把程式碼與參數凍結，測試資料不用來調整參數（§7.2.5）。
2. **依目標資料特性進行開發**。Open Images 的貓多為特寫，Animal-Pose 的照片清晰，COCO 的貓小、常閉眼。Mask2Former + SAM 2.1 在 Open Images 整體的 mask AP 較高。針對目標場景，在 Open Images 中與 COCO 貓咪大小相近的子集（輪廓佔畫面 < 15%），兩組的 mask AP 差異未達顯著。最後採用整體計時耗時較短的 YOLO11x-seg + SAM 2.1（§7.1）。
3. **量距離要考量資料屬性**：ViTPose++ 人體版姿態模型略為精準，但雙眼距離固定偏短 8.5%，且我們的資料是貓，所以改用 AP-10K 動物版（偏差 +2.0%）（§7.2.1）。
4. **眼睛中心用 SAM 質心**：位置誤差比 keypoint 低 37%，對量測不同貓右眼之距離非常重要（§7.2.2）。
5. **不隨意報告不確定的預測**：閘門擋下側臉、太小、看不到眼睛的貓，通過的再標示可信度；<ins>API 回傳的每個距離都附帶是否可量測與可信度</ins>（§7.2.3）。
6. **參數要有依據**：有文獻做法的以文獻為基準；在 COCO 上發現問題時先提出假設，再以實驗比較決定參數設定（§7.2.4）。
7. **毫米只是估計，但有獨立的尺度檢查**：<ins>COCO 沒有焦距資訊</ins>，改用能同時估計深度與焦距的 Depth Pro，並以照片中人的瞳距為檢查尺度（§7.3）。
8. **可直接重現與部署**：`git clone` + `docker compose up --build` 即可啟動網頁與 API，自動檢查 GPU、下載模型；附範例圖、CSV 與 API 回應供比對（§5、§6）。

**Future work**：判斷眼睛是否睜開、拆分合併的重疊偵測、擴大測試資料，以及在有真實尺寸的動物資料上檢驗毫米換算。

## 11. 專案結構

```
├── pipeline.py          # 量測主流程
├── metric.py            # 毫米估計（Depth Pro）
├── api/                 # FastAPI 與網頁介面
├── tools/               # 批次推論、評估與作圖工具
├── scripts/             # 模型下載、資料準備、Docker 啟動
├── configs/             # 人工排除清單
├── samples/             # 範例圖、標註圖、CSV、API 回應、人工標註 ground truth
├── docs/                # 架構圖與 README 的圖表
├── Dockerfile、docker-compose.yml
└── requirements.txt、.env.example
```

## 12. 授權與資料來源

- **YOLO11 / ultralytics 為 AGPL-3.0**：若公開部署本服務，需以 AGPL 相容方式提供原始碼。
- SAM 2、ViTPose：Apache-2.0。
- **Depth Pro**：權重為 Apple 研究授權，限研究用途。不需要毫米時設 `METRIC=0`，不會下載也不會載入。
- UniDepth v2（只用於比較）：CC BY-NC 4.0。
- 人類瞳距參考值：Dodgson (2004) [[20]](#參考文獻)。
- `samples/images/` 的 5 張圖來自 COCO val2017（各圖授權見 `samples/images/SOURCES.csv`）。
- 網頁範例圖 `api/static/examples/` 的 2 張圖分別取自 Encyclopaedia Britannica 與 Humane World for Animals 網站，僅供示範，著作權屬原權利人（出處見 `api/static/examples/SOURCES.md`）。
- 外部的 ground truth（Animal-Pose、Open Images）不隨本 repo 散佈。

## 參考文獻

1. Merkle et al., [State of the Art of Quality Assessment of Facial Images](https://arxiv.org/abs/2211.08030), arXiv:2211.08030, 2022.（整理 ISO/IEC 19794-5:2005 與 ISO/IEC 39794-5:2019 *Information technology — Biometric data interchange formats — Face image data* 對雙眼距離的要求）
2. Merino et al., [Peepers & Pixels: Human Recognition Accuracy on Low Resolution Faces](https://arxiv.org/abs/2503.20108), arXiv:2503.20108, 2025.
3. Li et al., [Face Recognition in Low Quality Images: A Survey](https://arxiv.org/abs/1805.11519), arXiv:1805.11519, 2018.
4. Kumar & Chellappa, [S2LD: Semi-Supervised Landmark Detection in Low Resolution Images and Impact on Face Verification](https://doi.org/10.1109/CVPRW50498.2020.00387), CVPR Workshops, 2020.
5. COCO Consortium, [Keypoint Evaluation（OKS 定義與各關鍵點 σ）](https://cocodataset.org/#keypoints-eval)（網頁）.
6. Yu et al., [AP-10K: A Benchmark for Animal Pose Estimation in the Wild](https://arxiv.org/abs/2108.12617), NeurIPS Datasets and Benchmarks Track, 2021.
7. AP-10K 資料集設定（OKS σ，眼睛 = 0.025），MMPose：[`configs/_base_/datasets/ap10k.py`](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/ap10k.py)（程式碼）.
8. Kirillov et al., [Segment Anything](https://doi.org/10.1109/ICCV51070.2023.00371), ICCV, 2023.
9. Ravi et al., [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714), arXiv:2408.00714, 2024.
10. Xu et al., [ViTPose++: Vision Transformer for Generic Body Pose Estimation](https://doi.org/10.1109/TPAMI.2023.3330016), IEEE TPAMI 46(2), 2024.
11. Cao et al., [Cross-Domain Adaptation for Animal Pose Estimation](https://doi.org/10.1109/ICCV.2019.00959), ICCV, 2019.（Animal-Pose 資料集）
12. Kuznetsova et al., [The Open Images Dataset V4: Unified Image Classification, Object Detection, and Visual Relationship Detection at Scale](https://doi.org/10.1007/s11263-020-01316-z), IJCV, 2020.（使用 [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) 的實例分割標註）
13. Cheng et al., [Masked-attention Mask Transformer for Universal Image Segmentation](https://doi.org/10.1109/CVPR52688.2022.00135), CVPR, 2022.（Mask2Former）
14. Jocher & Qiu, [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), version 11.0.0, 2024.（軟體，無正式論文；[文件](https://docs.ultralytics.com/models/yolo11/)）
15. Lin et al., [Microsoft COCO: Common Objects in Context](https://doi.org/10.1007/978-3-319-10602-1_48), ECCV, 2014.
16. Abate et al., [Head Pose Estimation: An Extensive Survey on Recent Techniques and Applications](https://doi.org/10.1016/j.patcog.2022.108591), Pattern Recognition 127, 108591, 2022.
17. Asperti & Filippini, [Deep Learning for Head Pose Estimation: A Survey](https://doi.org/10.1007/s42979-023-01796-z), SN Computer Science 4(4), 349, 2023.
18. Bochkovskii et al., [Depth Pro: Sharp Monocular Metric Depth in Less Than a Second](https://arxiv.org/abs/2410.02073), ICLR, 2025.
19. Piccinelli et al., [UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler](https://doi.org/10.1109/TPAMI.2025.3628473), IEEE TPAMI 48(3), 2026.
20. Dodgson, [Variation and Extrema of Human Interpupillary Distance](https://doi.org/10.1117/12.529999), Proc. SPIE 5291, Stereoscopic Displays and Virtual Reality Systems XI, 2004.
