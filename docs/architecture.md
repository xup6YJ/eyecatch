# 系統架構

![architecture](architecture.png)

（PNG 由 `python tools/make_arch_fig.py` 產生，只畫主流程與範例輸出；以下 Mermaid 版本與表格補上各步驟的門檻與細節）

```mermaid
flowchart LR
    subgraph SVC[服務層]
        API["FastAPI<br/>網頁 / ：登入 → 上傳 → 結果<br/>POST /v1/measure · /v1/visualize<br/>Swagger /docs · GET /health"]
        DOCKER["Docker (CUDA 12.1)<br/>models/ 以 volume 掛載"]
        BATCH["批次: pipeline.py --all<br/>tools/run_folder.py"]
    end

    IMG[輸入影像] --> YOLO["YOLO11x-seg<br/>conf ≥ 0.25, 只取目標物種"]
    YOLO -- bbox --> SAMO["SAM 2.1-L (bbox prompt)<br/>輪廓精修"]
    SAMO --> CHK{"與 YOLO mask<br/>IoU ≥ 0.5 ?"}
    CHK -- 是 --> OUTL["動物輪廓 mask<br/>[題 2]"]
    CHK -- 否, 退回 YOLO mask --> OUTL
    YOLO -- bbox --> POSE["ViTPose++-H<br/>AP-10K 動物 head<br/>L/R 眼、鼻 kp + score"]
    POSE --> GATE{"可量測性閘門<br/>雙眼 score≥0.5 · 鼻 score≥0.5<br/>IOD≥20px · 正面度≥0.9<br/>雙眼在自身輪廓內"}
    OUTL -.-> GATE
    GATE -- measurable 旗標 --> SAME["SAM 2.1-L 眼睛<br/>kp 正點 + 方框 (半邊長 0.20·IOD)<br/>multimask"]
    SAME --> CEN["眼睛中心 (並報、不混用)<br/>kp / mask 質心<br/>眼睛框 [題 2]"]
    CEN --> MEAS["IOD = ‖L−R‖ [題 3]<br/>R–R = ‖R_i−R_j‖ [題 4]<br/>像素、解剖學左右"]

    subgraph VAL[驗證]
        V1["開發集: Animal-Pose test 貓<br/>2-fold CV 調參 · pHash 無洩漏"]
        V2["最終測試: COCO val 人工盲標<br/>凍結後只評一次"]
        V3["精密度: 水平翻轉一致性"]
        V4["人工排除: 拼貼 / 鏡像 / 畫作"]
    end
    MEAS -.-> VAL
    SVC -.-> IMG
```

## 元件與檔案對應

| 階段 | 函式（`pipeline.py`） | 說明 |
|---|---|---|
| 偵測 | `detect()` | YOLO11x-seg，`conf=0.25`、`retina_masks=True`，依 x 座標由左至右編號 |
| 輪廓精修 | `contour()` | SAM 2.1-L bbox prompt；與 YOLO mask IoU < 0.5 時退回（`mask_src`） |
| 眼鼻定位 | `keypoints()` | ViTPose++-H AP-10K（索引 0=L_Eye, 1=R_Eye, 2=Nose），輸入 YOLO bbox |
| 閘門 | `gate()` | 5 條件，結果寫入 `gate_checks` 與 `measurable` |
| 眼睛分割 | `eye_masks()` | SAM 2.1-L，正點 + 方框（`EYE_BOX_PRIOR`：貓 0.20、羊 0.10），multimask 取預測分數最高者（v3.2，SAM 標準做法；v3/v3.1 為「含 kp 且面積 ≤1.2× 方框」中分數最高者）；失敗則眼睛框用 prompt 方框、無質心 |
| 量測 | `measure()` | 每隻 IOD、每對 R–R，各以 `kp` / `centroid` 計算 |
| 驗證 | `flip_check()`、`gt_iou()` | 翻轉一致性（mask IoU 匈牙利配對）、COCO GT 輪廓 IoU（僅 val） |
| 視覺化 | `draw()` | 輪廓、眼睛 mask/框、kp 與質心、IOD 與 R–R 標註 |
| API | `api/main.py` | 包裝 `process` / `measure` / `draw`；SAM2 predictor 有狀態，推論以 lock 序列化 |
