"""EyeCatch REST API — 包裝 pipeline.py (v3)

啟動:  uvicorn api.main:app --host 0.0.0.0 --port 8000
文件:  http://localhost:8000/docs  (Swagger UI)
驗證:  HTTP Basic (API_USER / API_PASSWORD) 或 header `X-API-Key: <API_KEY>`
設定:  SPECIES / REFINE / FLIP 等由環境變數讀取 (見 .env.example), 於 import pipeline 時生效
"""
import os, sys, base64, secrets, tempfile, threading, time
from typing import Optional

import cv2, numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, Security, UploadFile, status
from fastapi.security import APIKeyHeader, HTTPBasic, HTTPBasicCredentials

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pipeline as P  # noqa: E402  (載入 YOLO / ViTPose / SAM2, 約數十秒)

API_USER = os.environ.get("API_USER", "demo")
API_PASSWORD = os.environ.get("API_PASSWORD", "eyecatch-demo")
API_KEY = os.environ.get("API_KEY", "")
MAX_SIDE = int(os.environ.get("MAX_IMAGE_SIDE", "2048"))

app = FastAPI(
    title="EyeCatch API",
    version="3.0",
    description=("COCO 多隻動物 → 動物輪廓 / 眼睛分割 → 每隻雙眼距離 (IOD) 與兩兩右眼距離 (R–R)。\n\n"
                 f"目前物種: **{P.SPECIES}**；左右為動物自身的解剖學左右；所有距離單位為像素。\n\n"
                 "每個距離同時給兩種眼睛中心定義: `kp` (ViTPose keypoint) 與 `centroid` (SAM 2 眼睛 mask 質心)。\n"
                 "`measurable=false` 的動物不應採用其量測值 (未通過可量測性閘門)。"),
)
_basic = HTTPBasic(auto_error=False)
_key = APIKeyHeader(name="X-API-Key", auto_error=False)
_lock = threading.Lock()          # SAM2Predictor 持有影像特徵狀態, 推論需序列化


def auth(cred: Optional[HTTPBasicCredentials] = Security(_basic), key: Optional[str] = Security(_key)):
    if API_KEY and key and secrets.compare_digest(key, API_KEY):
        return "api-key"
    if cred and secrets.compare_digest(cred.username, API_USER) and secrets.compare_digest(cred.password, API_PASSWORD):
        return cred.username
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid credentials",
                        headers={"WWW-Authenticate": "Basic"})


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


def animal_json(i, a, per):
    eyes = {}
    for s, e in a["eyes"].items():
        eyes[s] = dict(keypoint=e["kp"], keypoint_score=e["kp_score"], centroid=e.get("centroid"),
                       eye_box_xyxy=e.get("eye_box"), eye_box_source=e.get("eye_box_src"),
                       mask_score=e.get("mask_score"), outline=polygon(e["mask"]) if "mask" in e else None)
    return dict(id=i, species=P.SPECIES, det_score=a["det_score"], box_xyxy=a["box"],
                mask_source=a.get("mask_src", "yolo"), outline=polygon(a["mask"]),
                measurable=a["measurable"], gate_checks=a["gate_checks"], frontal_ratio=a["frontal_ratio"],
                nose=a["nose"], eyes=eyes,
                IOD_px=dict(kp=per["IOD_kp_px"], centroid=per["IOD_centroid_px"]))


@app.get("/health", tags=["system"])
def health():
    return dict(status="ok", species=P.SPECIES, refine=P.REFINE, eye_box_half_iod=P.EYE_HALF,
                det_conf=P.DET_CONF, device=P.DEV)


@app.post("/v1/measure", tags=["measure"], dependencies=[Depends(auth)])
async def measure(image: UploadFile = File(..., description="JPEG / PNG 影像"),
                  vis: bool = Query(False, description="回傳 base64 JPEG 視覺化"),
                  flip_check: bool = Query(False, description="同時做水平翻轉一致性檢查 (時間約 ×2)")):
    buf = np.frombuffer(await image.read(), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "cannot decode image")
    H, W = bgr.shape[:2]
    if max(H, W) > MAX_SIDE:
        raise HTTPException(413, f"image side > {MAX_SIDE}px")
    t0 = time.perf_counter()
    with _lock:
        animals = P.process(bgr)
        per, pairs = P.measure(animals)
        fc = P.flip_check(animals, P.process(np.ascontiguousarray(bgr[:, ::-1])), W) if flip_check else None
    res = dict(image=dict(width=W, height=H, filename=image.filename), species=P.SPECIES,
               conventions=dict(units="pixel", left_right="anatomical (animal's own)",
                                eye_center_definitions=["kp", "centroid"]),
               n_animals=len(animals),
               animals=[animal_json(i, a, per[i]) for i, a in enumerate(animals)],
               right_eye_pairs=[dict(a=p["a"], b=p["b"], both_measurable=p["both_measurable"],
                                     RR_px=dict(kp=p["RR_kp_px"], centroid=p["RR_centroid_px"])) for p in pairs],
               time_ms=round(1000 * (time.perf_counter() - t0), 1))
    if fc is not None:
        res["flip_check"] = fc
    if vis:
        with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
            P.draw(bgr, animals, per, pairs, f.name)
            res["visualization_jpeg_base64"] = base64.b64encode(open(f.name, "rb").read()).decode()
    return res
