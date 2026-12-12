"""產生「羊眼 GT 標註」單檔 HTML (盲標: 不顯示任何模型預測)
對象: TARGET 結果中 bbox 短邊 >= MIN_SIDE 的每一隻偵測到的動物 (含未通過閘門者, 以評估閘門本身)
用法: TARGET=sheep python tools/make_annot_html.py  ->  outputs/annotate_sheep.html
標完在頁面按「下載 JSON」, 存成 data/gt/sheep_eyes_gt.json
"""
import os, io, json, glob, base64, random
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TARGET = os.environ.get("TARGET", "sheep")
MIN_SIDE, LONG, MARGIN = 48, 720, 0.10
IMG_DIRS = [os.path.join(ROOT, d) for d in ("data/coco/val_ge2", "data/coco/cand")]

items = []
for p in sorted(glob.glob(os.path.join(ROOT, "outputs", f"{TARGET}_json", "*.json"))):
    rep = json.load(open(p))
    path = next(os.path.join(d, rep["file"]) for d in IMG_DIRS if os.path.exists(os.path.join(d, rep["file"])))
    im = Image.open(path).convert("RGB")
    W, H = im.size
    for i, a in enumerate(rep["animals"]):
        x, y, w, h = a["bbox"]
        if min(w, h) < MIN_SIDE:
            continue
        mx, my = MARGIN * w, MARGIN * h
        x0, y0, x1, y1 = max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)
        crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
        s = LONG / max(crop.size)
        crop = crop.resize((round(crop.size[0] * s), round(crop.size[1] * s)), Image.BICUBIC)
        buf = io.BytesIO(); crop.save(buf, "JPEG", quality=88)
        items.append(dict(image_id=rep["image_id"], animal=i, bbox=a["bbox"],
                          x0=int(x0), y0=int(y0), scale=s,
                          src="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()))
random.Random(0).shuffle(items)   # 打散順序, 避免同一張圖連續出現造成的標註慣性
print(f"{len(items)} 隻 {TARGET} 待標註")

HTML = r"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>__T__ eye GT annotation</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#1c1c1c;color:#eee;display:flex;gap:16px;padding:14px}
#left{flex:0 0 auto} #right{flex:1;min-width:300px;font-size:14px;line-height:1.55}
#wrap{position:relative;display:inline-block;cursor:crosshair}
#img{display:block;max-height:86vh}
.dot{position:absolute;width:14px;height:14px;margin:-8px 0 0 -8px;border:2px solid;border-radius:50%;pointer-events:none}
.lab{position:absolute;font-weight:700;font-size:14px;pointer-events:none;text-shadow:0 0 3px #000}
button{font-size:14px;margin:3px 4px 3px 0;padding:6px 10px;border-radius:6px;border:1px solid #666;background:#333;color:#eee;cursor:pointer}
button:hover{background:#444} .step{font-size:18px;font-weight:700;margin:8px 0}
.R{color:#ffd400} .L{color:#ff4fd8} kbd{background:#333;border:1px solid #666;border-radius:4px;padding:0 5px}
#bar{height:6px;background:#333;border-radius:3px;margin:6px 0 12px} #fill{height:6px;background:#4caf50;border-radius:3px;width:0}
</style></head><body>
<div id="left"><div id="wrap"><img id="img"></div></div>
<div id="right">
 <div><b id="cnt"></b> <span id="meta" style="color:#999"></span></div><div id="bar"><div id="fill"></div></div>
 <div class="step" id="step"></div>
 <div>
  <button onclick="invisible()">此眼看不到 <kbd>X</kbd></button>
  <button onclick="noface()">整張臉看不到 / 非正常 <kbd>N</kbd></button><br>
  <button onclick="undo()">重標這隻 <kbd>Z</kbd></button>
  <button onclick="go(-1)">← 上一隻 <kbd>A</kbd></button>
  <button onclick="go(1)">下一隻 → <kbd>D</kbd></button>
 </div>
 <p><b>規則</b>（請盡量一致）:</p>
 <ul>
  <li>依序點 <span class="R">R = 羊「自己的」右眼</span>，再點 <span class="L">L = 羊「自己的」左眼</span>。<br>
      羊正面朝你時，牠的右眼在<b>畫面左邊</b>。</li>
  <li>點在<b>眼球（瞳孔/虹膜）的中心</b>，不是眼角或眼眶。</li>
  <li>眼睛被遮住、在側臉另一面看不到 → 按「此眼看不到」。只能靠推測位置的，也算看不到。</li>
  <li>畫面是背影、臉不在畫面中、或框到的不是一隻羊 → 按「整張臉看不到」。</li>
  <li>兩眼都處理完會自動跳下一隻。進度自動存在瀏覽器 (localStorage)，可隨時關掉再開。</li>
 </ul>
 <button onclick="download()" style="background:#2e7d32">下載 JSON</button>
 <span id="done" style="color:#9f9"></span>
 <p style="color:#999">存成 <code>data/gt/__T___eyes_gt.json</code> 交回。</p>
</div>
<script>
const ITEMS = __ITEMS__;
const KEY = "eyegt___T__";
let ann = JSON.parse(localStorage.getItem(KEY) || "{}");
let k = 0; while (k < ITEMS.length - 1 && done(ITEMS[k])) k++;
const img = document.getElementById("img"), wrap = document.getElementById("wrap");
function id(it){return it.image_id + "_" + it.animal}
function cur(){const i = id(ITEMS[k]); if (!ann[i]) ann[i] = {image_id:ITEMS[k].image_id, animal:ITEMS[k].animal, bbox:ITEMS[k].bbox}; return ann[i]}
function done(it){const a = ann[id(it)]; return a && (a.face_visible === false || ("right" in a && "left" in a))}
function save(){localStorage.setItem(KEY, JSON.stringify(ann)); render()}
function nextSide(){const a = cur(); return !("right" in a) ? "right" : !("left" in a) ? "left" : null}
function render(){
  const it = ITEMS[k], a = cur();
  if (img.dataset.k != k){img.src = it.src; img.dataset.k = k}
  document.getElementById("cnt").textContent = `${k+1} / ${ITEMS.length}`;
  document.getElementById("meta").textContent = `image ${it.image_id} · #${it.animal}`;
  const nd = ITEMS.filter(done).length;
  document.getElementById("fill").style.width = (100*nd/ITEMS.length) + "%";
  document.getElementById("done").textContent = `已完成 ${nd}/${ITEMS.length}`;
  const s = nextSide();
  document.getElementById("step").innerHTML = a.face_visible === false ? "已標：整張臉看不到" :
     s === "right" ? '請點 <span class="R">R（羊的右眼）</span>' : s === "left" ? '請點 <span class="L">L（羊的左眼）</span>' : "這隻完成";
  wrap.querySelectorAll(".dot,.lab").forEach(e => e.remove());
  const sc = img.clientWidth / img.naturalWidth;
  for (const side of ["right","left"]) {
    const p = a[side]; if (!p) continue;
    const x = ((p[0] - it.x0) * it.scale) * sc, y = ((p[1] - it.y0) * it.scale) * sc;
    const c = side === "right" ? "#ffd400" : "#ff4fd8";
    const d = document.createElement("div"); d.className = "dot"; d.style.cssText = `left:${x}px;top:${y}px;border-color:${c}`;
    const l = document.createElement("div"); l.className = "lab"; l.textContent = side[0].toUpperCase();
    l.style.cssText = `left:${x+9}px;top:${y-20}px;color:${c}`; wrap.append(d, l);
  }
}
img.onload = render;
wrap.onclick = e => {
  const s = nextSide(); if (!s || cur().face_visible === false) return;
  const r = img.getBoundingClientRect(), it = ITEMS[k];
  const px = (e.clientX - r.left) * img.naturalWidth / r.width, py = (e.clientY - r.top) * img.naturalHeight / r.height;
  cur()[s] = [it.x0 + px / it.scale, it.y0 + py / it.scale];      // 回到原圖座標
  cur().face_visible = true; save(); if (!nextSide()) setTimeout(() => go(1), 250);
};
function invisible(){const s = nextSide(); if (!s) return; cur()[s] = null; cur().face_visible = true; save(); if (!nextSide()) setTimeout(() => go(1), 250)}
function noface(){const a = cur(); delete a.right; delete a.left; a.face_visible = false; save(); setTimeout(() => go(1), 250)}
function undo(){const a = cur(); delete a.right; delete a.left; delete a.face_visible; save()}
function go(d){k = Math.max(0, Math.min(ITEMS.length - 1, k + d)); render()}
function download(){
  const out = {target:"__T__", convention:"anatomical left/right of the animal; point = eyeball center; null = not visible",
               created:new Date().toISOString(), n_items:ITEMS.length, annotations:Object.values(ann)};
  const b = new Blob([JSON.stringify(out, null, 1)], {type:"application/json"});
  const u = URL.createObjectURL(b); const x = document.createElement("a"); x.href = u; x.download = "__T___eyes_gt.json"; x.click();
}
document.onkeydown = e => {const c = e.key.toLowerCase();
  if (c === "x") invisible(); else if (c === "n") noface(); else if (c === "z") undo();
  else if (c === "a" || e.key === "ArrowLeft") go(-1); else if (c === "d" || e.key === "ArrowRight") go(1)};
window.onresize = render; render();
</script></body></html>"""
out = os.path.join(ROOT, "outputs", f"annotate_{TARGET}.html")
open(out, "w").write(HTML.replace("__ITEMS__", json.dumps(items)).replace("__T__", TARGET))
os.makedirs(os.path.join(ROOT, "data/gt"), exist_ok=True)
print("->", os.path.abspath(out), f"{os.path.getsize(out)/1e6:.1f} MB")
