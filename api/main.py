"""EyeCatch REST API — 包裝 pipeline.py (v3)

啟動:  uvicorn api.main:app --host 0.0.0.0 --port 8000
頁面:  http://localhost:8000/docs  (Swagger UI; 頁首即顯示測試帳號)
驗證:  HTTP Basic (API_USER / API_PASSWORD); 若設定 API_KEY 則另可用 header `X-API-Key`
設定:  SPECIES / REFINE / FLIP 等由環境變數讀取 (見 .env.example), 於 import pipeline 時生效
公制:  METRIC=1 (預設) 時另以 Depth Pro 估計 mm (metric.py; 驗證見 README §7.3)
"""
import os, sys, secrets, tempfile, threading, time
from typing import Optional

import cv2, numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Security, UploadFile, status
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from fastapi.security import APIKeyHeader, HTTPBasic, HTTPBasicCredentials

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402
if not torch.cuda.is_available():  # 沒有 GPU 就不啟動 (pipeline 以 CUDA 執行; 見 README「系統需求」)
    raise SystemExit("\n錯誤：找不到可用的 NVIDIA GPU，EyeCatch 無法執行。\n"
                     "ERROR: no usable NVIDIA GPU found. EyeCatch requires a CUDA GPU.\n"
                     "請確認 nvidia-smi 可執行；Docker 需安裝 NVIDIA Container Toolkit 並以 --gpus all 啟動。\n")

import pipeline as P  # noqa: E402  (載入 YOLO / ViTPose / SAM2, 約數十秒)
import metric as MM  # noqa: E402  (公制估計; METRIC=0 時不載入)
MM.load()

API_USER = os.environ.get("API_USER", "demo")
API_PASSWORD = os.environ.get("API_PASSWORD", "eyecatch-demo")
API_KEY = os.environ.get("API_KEY", "")
MAX_SIDE = int(os.environ.get("MAX_IMAGE_SIDE", "2048"))
ZH = {"cat": "貓", "sheep": "羊", "dog": "狗"}.get(P.SPECIES, P.SPECIES)

DESCRIPTION = f"""
上傳一張有多隻**{ZH}**的照片 → 回傳每隻的**輪廓、眼睛**、**雙眼距離**，以及任兩隻之間的**右眼距離**。
單位以**像素**為主；另附 **mm 估計值**（Depth Pro 單目深度估計，雙眼距離推算誤差約 ±13%，見 README §7.3 與 §9 限制）。

---

### 🔑 測試帳號
| 帳號 | 密碼 |
|---|---|
| `{API_USER}` | `{API_PASSWORD}` |

### 使用步驟
1. 點本說明下方右側的綠色 **Authorize** 🔒，輸入上面的帳號密碼 → Authorize → Close
2. 展開下面任一個功能 → 選一張圖片 → **Execute**
3. 想直接**看圖** → 用「② 視覺化」；要**數字** → 用「① 量測」

### 上傳限制
- 格式：**JPEG / PNG**（無法解碼時回傳 HTTP 400）
- 影像長邊上限 **{MAX_SIDE} px**（超過時回傳 HTTP 413；可在 `.env` 以 `MAX_IMAGE_SIDE` 調整）
- 眼睛座標、輪廓座標與像素距離都以**上傳的影像尺寸**為準；先縮圖會影響輸出結果

### 讀結果時注意
- 左右 = **{ZH}自己的**左右（正面朝鏡頭時，牠的右眼在畫面左邊）
- 每個距離給兩種眼睛中心：`centroid`（眼睛 mask 質心，**建議採用**）與 `kp`（keypoint）
- `可量測 = false` 的{ZH}（側臉、太小、看不到眼睛…）**數值僅供參考**
- `可信度`：雙眼距離 ≥ 30 px 為「高」、20–30 px 為「中」（臉越小，左右眼越容易弄反；見 README §7.2.3）
- mm 是**估計值**：由單張照片估深度與焦距換算，沒有相機參數；請搭配不確定度解讀
"""

app = FastAPI(
    title=f"EyeCatch：{ZH}眼睛量測 API", version="3.1", description=DESCRIPTION,
    openapi_tags=[{"name": "功能"}, {"name": "系統"}],
    swagger_ui_parameters={
        "defaultModelsExpandDepth": -1,      # 隱藏底部 Schemas
        "docExpansion": "list",
        "tryItOutEnabled": True,             # 不用再按 Try it out
        "displayRequestDuration": True,
    },
)
_basic = HTTPBasic(auto_error=False, description=f"測試帳號 {API_USER} / {API_PASSWORD}")
_key = APIKeyHeader(name="X-API-Key", auto_error=False)
_lock = threading.Lock()          # SAM2Predictor 持有影像特徵狀態, 推論需序列化


def _check_basic(cred):
    return bool(cred) and secrets.compare_digest(cred.username, API_USER) and secrets.compare_digest(cred.password, API_PASSWORD)


def _deny():
    # 刻意不回 WWW-Authenticate: Basic —— 否則瀏覽器會跳出原生登入框並快取帳密,
    # 之後在 /docs 不按 Authorize 也會自動帶帳密, 看起來像「不用登入」。
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "未登入或帳號密碼錯誤：請先按 /docs 頁面上的 Authorize（測試帳號見頁首）")


# 網頁登入: /v1/login 驗證帳密後發一次性 token (記憶體保存, TOKEN_TTL 秒後失效); 網頁之後以 Bearer token 呼叫
TOKEN_TTL = int(os.environ.get("TOKEN_TTL_SEC", str(8 * 3600)))
_tokens = {}                       # token -> (username, expiry)


def _check_bearer(request: Request):
    h = request.headers.get("authorization", "")
    if not h.lower().startswith("bearer "):
        return None
    t = _tokens.get(h[7:].strip())
    if t and t[1] > time.time():
        return t[0]
    return None


if API_KEY:                        # 有設定 API_KEY 才在 Swagger 顯示 API Key 登入
    def auth(request: Request, cred: Optional[HTTPBasicCredentials] = Security(_basic), key: Optional[str] = Security(_key)):
        if key and secrets.compare_digest(key, API_KEY):
            return "api-key"
        u = _check_bearer(request)
        return u or (cred.username if _check_basic(cred) else _deny())
else:
    def auth(request: Request, cred: Optional[HTTPBasicCredentials] = Security(_basic)):
        u = _check_bearer(request)
        return u or (cred.username if _check_basic(cred) else _deny())


def polygon(mask, eps_ratio=0.003):
    """輪廓 mask → 簡化多邊形 (外輪廓, 由大到小)"""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in sorted(cs, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < 20:
            continue
        a = cv2.approxPolyDP(c, eps_ratio * cv2.arcLength(c, True), True)
        out.append(a.reshape(-1, 2).tolist())
    return out


def r1(v):
    return None if v is None else round(float(v), 1)


def animal_json(i, a, per):
    eyes = {}
    for s, e in a["eyes"].items():
        eyes[s] = dict(keypoint=e["kp"], keypoint_score=e["kp_score"], centroid=e.get("centroid"),
                       eye_box_xyxy=e.get("eye_box"), eye_box_source=e.get("eye_box_src"),
                       mask_score=e.get("mask_score"), outline=polygon(e["mask"]) if "mask" in e else None)
    return dict(id=i, species=P.SPECIES, det_score=a["det_score"], box_xyxy=a["box"],
                mask_source=a.get("mask_src", "yolo"), outline=polygon(a["mask"]),
                measurable=a["measurable"], confidence=per.get("confidence"), gate_checks=a["gate_checks"], frontal_ratio=a["frontal_ratio"],
                nose=a["nose"], eyes=eyes,
                IOD_px=dict(kp=per["IOD_kp_px"], centroid=per["IOD_centroid_px"]),
                IOD_mm=dict(kp=per.get("IOD_kp_mm"), centroid=per.get("IOD_centroid_mm")),
                head_depth_m=dict(kp=per.get("Z_head_kp_m"), centroid=per.get("Z_head_centroid_m")))


async def _read(image: UploadFile):
    bgr = cv2.imdecode(np.frombuffer(await image.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "無法讀取圖片（請上傳 JPEG / PNG）")
    if max(bgr.shape[:2]) > MAX_SIDE:
        raise HTTPException(413, f"圖片邊長超過 {MAX_SIDE}px")
    return bgr


IMG = File(..., description="照片（JPEG / PNG）")
CONF_ZH = {"high": "高", "medium": "中"}       # 可信度：依雙眼距離分級（README §7.2.3）


class Login(BaseModel):
    username: str
    password: str


@app.get("/", include_in_schema=False)
def root():
    """網頁介面: 登入頁 → 上傳量測頁 (api/static/index.html)"""
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html"))


EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "examples")
EXAMPLES = ("cat.jpg", "cat2.jpg")   # 網頁上「使用範例圖」的測試影像


@app.get("/v1/examples/{name}", include_in_schema=False)
def example_image(name: str):
    """網頁上可直接選用的範例圖（只提供白名單內的檔案）"""
    if name not in EXAMPLES:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "找不到範例圖")
    return FileResponse(os.path.join(EXAMPLES_DIR, name), media_type="image/jpeg")


@app.get("/v1/ui-config", include_in_schema=False)
def ui_config():
    """登入頁要顯示的提示 (測試帳號與物種)"""
    return dict(species=P.SPECIES, species_zh=ZH, demo_user=API_USER, demo_password=API_PASSWORD, max_side=MAX_SIDE)


@app.post("/v1/login", include_in_schema=False)
def login(body: Login):
    if not (secrets.compare_digest(body.username, API_USER) and secrets.compare_digest(body.password, API_PASSWORD)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "帳號或密碼錯誤")
    now = time.time()
    for k in [k for k, v in _tokens.items() if v[1] < now]:
        del _tokens[k]
    tok = secrets.token_urlsafe(32)
    _tokens[tok] = (body.username, now + TOKEN_TTL)
    return dict(token=tok, expires_in=TOKEN_TTL)


@app.post("/v1/measure", tags=["功能"], dependencies=[Depends(auth)],
          summary="① 量測：上傳照片 → 雙眼距離、右眼距離（JSON）",
          description="回傳最上方的 `摘要` 是可直接閱讀的結果；`animals` / `right_eye_pairs` 為完整細節"
                      "（輪廓多邊形、眼睛框、keypoint 與質心座標、閘門各條件）。")
async def measure(image: UploadFile = IMG,
                  flip_check: bool = Query(False, description="進階：同時做水平翻轉一致性檢查（時間約 ×2）")):
    bgr = await _read(image)
    H, W = bgr.shape[:2]
    t0 = time.perf_counter()
    with _lock:
        animals = P.process(bgr)
        per, pairs = P.measure(animals)
        mi = MM.add_mm(bgr, animals, per, pairs)
        fc = P.flip_check(animals, P.process(np.ascontiguousarray(bgr[:, ::-1])), W) if flip_check else None
    summary = {
        f"{ZH}的數量": len(animals),
        "每隻雙眼距離_px": [{"編號": i, "可量測": a["measurable"], "可信度": CONF_ZH.get(per[i].get("confidence")), "質心": r1(per[i]["IOD_centroid_px"]),
                          "keypoint": r1(per[i]["IOD_kp_px"])} for i, a in enumerate(animals)],
        "兩兩右眼距離_px": [{"配對": f"#{p['a']} – #{p['b']}", "兩隻皆可量測": p["both_measurable"], "可信度": CONF_ZH.get(p.get("confidence")),
                          "質心": r1(p["RR_centroid_px"]), "keypoint": r1(p["RR_kp_px"])} for p in pairs],
    }
    if mi:
        summary["每隻雙眼距離_mm"] = [{"編號": i, "可量測": a["measurable"], "質心": r1(per[i]["IOD_centroid_mm"]),
                                    "keypoint": r1(per[i]["IOD_kp_mm"])} for i, a in enumerate(animals)]
        summary["兩兩右眼距離_mm"] = [{"配對": f"#{p['a']} – #{p['b']}", "兩隻皆可量測": p["both_measurable"],
                                    "質心": r1(p["RR_centroid_mm"]), "keypoint": r1(p["RR_kp_mm"])} for p in pairs]
        summary["mm 說明"] = (f"mm 為 Depth Pro 單目深度估計值（不需相機參數）；雙眼距離單張推算誤差約 ±{mi['iod_mm_uncertainty']:.0%}，"
                            "右眼距離另含兩隻的相對深度誤差（未直接驗證）。像素值為主要結果。")
    res = dict(摘要=summary,
               image=dict(width=W, height=H, filename=image.filename), species=P.SPECIES,
               conventions=dict(units="pixel (primary); *_mm = monocular metric-depth estimate" if mi else "pixel",
                                left_right="anatomical (animal's own)",
                                eye_center_definitions=["centroid (recommended)", "kp"]),
               metric=mi,
               n_animals=len(animals),
               animals=[animal_json(i, a, per[i]) for i, a in enumerate(animals)],
               right_eye_pairs=[dict(a=p["a"], b=p["b"], both_measurable=p["both_measurable"], confidence=p.get("confidence"),
                                     RR_px=dict(kp=p["RR_kp_px"], centroid=p["RR_centroid_px"]),
                                     RR_mm=dict(kp=p.get("RR_kp_mm"), centroid=p.get("RR_centroid_mm"))) for p in pairs],
               time_ms=round(1000 * (time.perf_counter() - t0), 1))
    if fc is not None:
        res["flip_check"] = fc
    return res


@app.post("/v1/visualize", tags=["功能"], dependencies=[Depends(auth)],
          summary="② 視覺化：上傳照片 → 直接回傳標註好的圖片",
          description=f"圖上會畫出每隻{ZH}的輪廓、眼睛（黃 = 右眼、洋紅 = 左眼）、雙眼距離與右眼連線；"
                      "像素標籤格式為 `keypoint / 質心`，下方 `~xx mm` / `~xx cm` 為質心的公制估計值。"
                      "灰色眼睛 = 未通過可量測性檢查。",
          response_class=Response, responses={200: {"content": {"image/jpeg": {}}, "description": "標註後的 JPEG"}})
async def visualize(image: UploadFile = IMG):
    bgr = await _read(image)
    with _lock:
        animals = P.process(bgr)
        per, pairs = P.measure(animals)
        MM.add_mm(bgr, animals, per, pairs)
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        P.draw(bgr, animals, per, pairs, f.name)
        MM.annotate(f.name, animals, per, pairs)
        data = open(f.name, "rb").read()
    return Response(data, media_type="image/jpeg")


@app.get("/health", tags=["系統"], summary="服務狀態（不需登入）")
def health():
    return dict(status="ok", species=P.SPECIES, refine=P.REFINE, eye_box_half_iod=P.EYE_HALF,
                det_conf=P.DET_CONF, device=P.DEV, metric_mm=MM.ENABLED,
                metric_model=MM.MODEL_NAME if MM.ENABLED else None)
