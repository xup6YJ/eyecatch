"""最終測試集盲標工具 (單檔 HTML), 一頁 = 一張 COCO val2017 影像 (≥2 隻 SPECIES)
- 左: 整張原圖, 每隻 GT 動物以編號 + 虛線框標示; 已標的眼睛與「兩兩右眼連線」即時顯示
- 右: 目前這隻的放大圖 (在這裡點較準); 兩邊都可點
- 不顯示任何模型預測 (框是 COCO GT 實例框, 只用來指出「這是第幾隻」)
- 輸出 JSON 格式與 tools/eval_gt_v3.py 相容 (以 COCO ann_id 為鍵, 原圖座標)
用法: SPECIES=cat python tools/make_annot_v3.py -> outputs/annotate_<species>_val.html
"""
import os, io, json, base64, contextlib
from pycocotools.coco import COCO

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPECIES = os.environ.get("SPECIES", "cat")
CID = {"cat": 17, "sheep": 20, "dog": 18}[SPECIES]
ZH = {"cat": "貓", "sheep": "羊", "dog": "狗"}[SPECIES]

with contextlib.redirect_stdout(io.StringIO()):
    c = COCO(os.path.join(ROOT, "data/coco/annotations/instances_val2017.json"))
ids = json.load(open(os.path.join(ROOT, f"data/coco/{SPECIES}_val2017_ids.json")))
pages = []
for iid in ids:
    info = c.imgs[iid]
    raw = open(os.path.join(ROOT, "data/coco/val_ge2", info["file_name"]), "rb").read()
    anns = sorted(c.loadAnns(c.getAnnIds(imgIds=iid, catIds=[CID], iscrowd=False)), key=lambda a: a["bbox"][0])
    pages.append(dict(image_id=iid, W=info["width"], H=info["height"],
                      src="data:image/jpeg;base64," + base64.b64encode(raw).decode(),
                      animals=[dict(ann_id=a["id"], bbox=a["bbox"]) for a in anns]))
print(f"{len(pages)} 張, {sum(len(p['animals']) for p in pages)} 隻{ZH}")

HTML = r"""<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>__ZH__眼睛 GT 標註 (COCO val)</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#1c1c1c;color:#eee;padding:10px}
#top{display:flex;gap:14px;align-items:flex-start}
canvas{background:#000;cursor:crosshair;display:block}
#side{min-width:300px;font-size:14px;line-height:1.5}
button{font-size:14px;margin:3px 4px 3px 0;padding:5px 9px;border-radius:6px;border:1px solid #666;background:#333;color:#eee;cursor:pointer}
button:hover{background:#444} button.on{background:#1565c0;border-color:#64b5f6}
.step{font-size:18px;font-weight:700;margin:6px 0} .R{color:#ffd400} .L{color:#ff4fd8}
kbd{background:#333;border:1px solid #666;border-radius:4px;padding:0 5px}
#bar{height:6px;background:#333;border-radius:3px;margin:6px 0} #fill{height:6px;background:#4caf50;border-radius:3px;width:0}
ul{padding-left:18px;margin:4px 0}
</style></head><body>
<div><b id="cnt"></b> <span id="meta" style="color:#999"></span> <span id="done" style="color:#9f9;margin-left:10px"></span></div>
<div id="bar"><div id="fill"></div></div>
<div id="top">
 <div><div style="color:#aaa">整張圖（所有__ZH__）</div><canvas id="full"></canvas></div>
 <div><div style="color:#aaa" id="ztitle">放大</div><canvas id="zoom"></canvas></div>
 <div id="side">
  <div id="cats"></div>
  <div class="step" id="step"></div>
  <button onclick="invisible()">此眼看不到 <kbd>X</kbd></button>
  <button onclick="noface()">這隻臉看不到 <kbd>N</kbd></button><br>
  <button onclick="redo()">重標這隻 <kbd>Z</kbd></button>
  <button onclick="nextCat(1)">下一隻 <kbd>Tab</kbd></button><br>
  <button onclick="goPage(-1)">← 上一張圖 <kbd>A</kbd></button>
  <button onclick="goPage(1)">下一張圖 → <kbd>D</kbd></button>
  <p><b>規則</b></p>
  <ul>
   <li>每張圖要把<b>每一隻</b>__ZH__都標完（上方按鈕可切換目前這隻）。</li>
   <li>每隻依序點 <span class="R">R = __ZH__「自己的」右眼</span>，再點 <span class="L">L = 左眼</span>。正面朝你時，牠的右眼在<b>畫面左邊</b>。</li>
   <li>點在<b>眼球（瞳孔）中心</b>。左右兩個畫面都能點，放大圖較準。</li>
   <li>眼睛被遮住、在另一側看不到、只能用猜的 → <kbd>X</kbd>。背影/臉不在畫面 → <kbd>N</kbd>。</li>
   <li>整張圖上的黃色細線 = 兩隻的右眼連線（即題目第 4 題要量的距離），可用來檢查有沒有點錯隻。</li>
   <li>進度自動存在瀏覽器，可隨時關掉再開。</li>
  </ul>
  <button onclick="download()" style="background:#2e7d32">下載 JSON</button>
  <div style="color:#999">存成 <code>data/gt/__T___val_eyes_gt.json</code></div>
 </div>
</div>
<script>
var PAGES = __PAGES__;
var KEY = "eyegt_v3___T__";
var COL = ["#ff5050","#50a0ff","#50dc78","#ffc800","#c878ff","#00dcdc"];
var ann = JSON.parse(localStorage.getItem(KEY) || "{}");
var pg = 0, ai = 0, img = new Image();
var full = document.getElementById("full"), zoom = document.getElementById("zoom");
var fctx = full.getContext("2d"), zctx = zoom.getContext("2d");
var FS = 1, ZR = null;   // full scale; zoom region {x0,y0,s}

function A(p, i){ var a = PAGES[p].animals[i]; var k = String(a.ann_id);
  if (!ann[k]) ann[k] = {image_id: PAGES[p].image_id, ann_id: a.ann_id, bbox: a.bbox}; return ann[k]; }
function isDone(p, i){ var a = ann[String(PAGES[p].animals[i].ann_id)];
  return !!a && (a.face_visible === false || (("right" in a) && ("left" in a))); }
function pageDone(p){ for (var i = 0; i < PAGES[p].animals.length; i++) if (!isDone(p, i)) return false; return true; }
function side(){ var a = A(pg, ai); if (a.face_visible === false) return null;
  return !("right" in a) ? "right" : !("left" in a) ? "left" : null; }
function save(){ localStorage.setItem(KEY, JSON.stringify(ann)); }

function loadPage(){
  img = new Image(); img.onload = function(){ layout(); draw(); }; img.src = PAGES[pg].src;
  ai = 0; while (ai < PAGES[pg].animals.length - 1 && isDone(pg, ai)) ai++;
}
function layout(){
  var P = PAGES[pg], maxW = Math.min(window.innerWidth * 0.45, 760), maxH = window.innerHeight - 90;
  FS = Math.min(maxW / P.W, maxH / P.H, 2);
  full.width = Math.round(P.W * FS); full.height = Math.round(P.H * FS);
}
function zoomRegion(){
  var b = PAGES[pg].animals[ai].bbox, m = 0.12;
  var x0 = Math.max(0, b[0] - m * b[2]), y0 = Math.max(0, b[1] - m * b[3]);
  var x1 = Math.min(PAGES[pg].W, b[0] + b[2] * (1 + m)), y1 = Math.min(PAGES[pg].H, b[1] + b[3] * (1 + m));
  var maxW = Math.min(window.innerWidth * 0.33, 620), maxH = window.innerHeight - 90;
  var s = Math.min(maxW / (x1 - x0), maxH / (y1 - y0), 6);
  return {x0: x0, y0: y0, w: x1 - x0, h: y1 - y0, s: s};
}
function mark(ctx, x, y, col, r, label){
  ctx.strokeStyle = "#000"; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke();
  ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(x - r - 3, y); ctx.lineTo(x + r + 3, y); ctx.moveTo(x, y - r - 3); ctx.lineTo(x, y + r + 3); ctx.lineWidth = 1; ctx.stroke();
  if (label){ ctx.font = "bold 13px sans-serif"; ctx.fillStyle = "#000"; ctx.fillText(label, x + r + 3, y - r - 1); ctx.fillStyle = col; ctx.fillText(label, x + r + 2, y - r - 2); }
}
function draw(){
  var P = PAGES[pg], i, a, b;
  fctx.drawImage(img, 0, 0, full.width, full.height);
  for (i = 0; i < P.animals.length; i++){                     // GT 框 + 編號
    b = P.animals[i].bbox; fctx.setLineDash(i === ai ? [] : [6, 5]); fctx.lineWidth = i === ai ? 3 : 1.5;
    fctx.strokeStyle = COL[i % COL.length]; fctx.strokeRect(b[0] * FS, b[1] * FS, b[2] * FS, b[3] * FS);
    fctx.setLineDash([]); fctx.font = "bold 16px sans-serif"; fctx.fillStyle = "#000";
    fctx.fillRect(b[0] * FS, b[1] * FS, 26, 20); fctx.fillStyle = COL[i % COL.length]; fctx.fillText("#" + (i + 1), b[0] * FS + 2, b[1] * FS + 16);
  }
  var rs = [];
  for (i = 0; i < P.animals.length; i++){                     // 已標眼睛
    a = ann[String(P.animals[i].ann_id)]; if (!a) continue;
    if (a.right){ mark(fctx, a.right[0] * FS, a.right[1] * FS, "#ffd400", 5, (i + 1) + "R"); rs.push(a.right); }
    if (a.left) mark(fctx, a.left[0] * FS, a.left[1] * FS, "#ff4fd8", 5, (i + 1) + "L");
  }
  fctx.strokeStyle = "#ffd400"; fctx.lineWidth = 1; fctx.setLineDash([4, 3]);   // 兩兩右眼連線
  for (i = 0; i < rs.length; i++) for (var j = i + 1; j < rs.length; j++){
    fctx.beginPath(); fctx.moveTo(rs[i][0] * FS, rs[i][1] * FS); fctx.lineTo(rs[j][0] * FS, rs[j][1] * FS); fctx.stroke(); }
  fctx.setLineDash([]);
  ZR = zoomRegion(); zoom.width = Math.round(ZR.w * ZR.s); zoom.height = Math.round(ZR.h * ZR.s);
  zctx.imageSmoothingEnabled = true;
  zctx.drawImage(img, ZR.x0, ZR.y0, ZR.w, ZR.h, 0, 0, zoom.width, zoom.height);
  a = ann[String(P.animals[ai].ann_id)];
  if (a){ if (a.right) mark(zctx, (a.right[0] - ZR.x0) * ZR.s, (a.right[1] - ZR.y0) * ZR.s, "#ffd400", 7, "R");
          if (a.left) mark(zctx, (a.left[0] - ZR.x0) * ZR.s, (a.left[1] - ZR.y0) * ZR.s, "#ff4fd8", 7, "L"); }
  document.getElementById("ztitle").innerHTML = '放大：<b style="color:' + COL[ai % COL.length] + '">#' + (ai + 1) + "</b>";
  var h = "";
  for (i = 0; i < P.animals.length; i++)
    h += '<button class="' + (i === ai ? "on" : "") + '" onclick="ai=' + i + ';draw()">#' + (i + 1) + (isDone(pg, i) ? " ✓" : "") + "</button>";
  document.getElementById("cats").innerHTML = "本圖的" + "__ZH__" + "：" + h;
  var s = side(), st = A(pg, ai);
  document.getElementById("step").innerHTML = st.face_visible === false ? "#" + (ai + 1) + " 已標：臉看不到" :
    s === "right" ? '#' + (ai + 1) + ' 請點 <span class="R">R（右眼）</span>' :
    s === "left" ? '#' + (ai + 1) + ' 請點 <span class="L">L（左眼）</span>' : "#" + (ai + 1) + " 完成";
  var np = 0, na = 0, tot = 0;
  for (var p = 0; p < PAGES.length; p++){ if (pageDone(p)) np++; for (i = 0; i < PAGES[p].animals.length; i++){ tot++; if (isDone(p, i)) na++; } }
  document.getElementById("cnt").textContent = "圖 " + (pg + 1) + " / " + PAGES.length;
  document.getElementById("meta").textContent = "image " + P.image_id + " · " + P.animals.length + " 隻";
  document.getElementById("done").textContent = "已完成 " + np + "/" + PAGES.length + " 張、" + na + "/" + tot + " 隻";
  document.getElementById("fill").style.width = (100 * na / tot) + "%";
}
function afterMark(){
  save();
  if (side() === null){
    if (!pageDone(pg)){ setTimeout(function(){ nextCat(1); }, 200); }
    else if (pg < PAGES.length - 1){ draw(); setTimeout(function(){ goPage(1); }, 500); return; }
  }
  draw();
}
function put(x, y){ var s = side(); if (!s) return; var a = A(pg, ai); a[s] = [x, y]; a.face_visible = true; afterMark(); }
full.onclick = function(e){ var r = full.getBoundingClientRect(); put((e.clientX - r.left) / FS, (e.clientY - r.top) / FS); };
zoom.onclick = function(e){ var r = zoom.getBoundingClientRect(); put(ZR.x0 + (e.clientX - r.left) / ZR.s, ZR.y0 + (e.clientY - r.top) / ZR.s); };
function invisible(){ var s = side(); if (!s) return; var a = A(pg, ai); a[s] = null; a.face_visible = true; afterMark(); }
function noface(){ var a = A(pg, ai); delete a.right; delete a.left; a.face_visible = false; afterMark(); }
function redo(){ var a = A(pg, ai); delete a.right; delete a.left; delete a.face_visible; save(); draw(); }
function nextCat(d){ var n = PAGES[pg].animals.length;
  for (var k = 1; k <= n; k++){ var j = (ai + d * k + n * 2) % n; if (!isDone(pg, j)){ ai = j; draw(); return; } }
  ai = (ai + d + n) % n; draw(); }
function goPage(d){ pg = Math.max(0, Math.min(PAGES.length - 1, pg + d)); loadPage(); }
function download(){
  var miss = 0; for (var p = 0; p < PAGES.length; p++) for (var i = 0; i < PAGES[p].animals.length; i++) if (!isDone(p, i)) miss++;
  if (miss && !confirm("還有 " + miss + " 隻沒標完，仍要下載？")) return;
  var out = {species: "__T__", split: "val2017", unit: "per COCO GT instance; whole image shown",
             convention: "anatomical left/right of the animal; point = eyeball center; null = not visible; face_visible=false = face not visible",
             created: new Date().toISOString(), n_images: PAGES.length, annotations: Object.keys(ann).map(function(k){ return ann[k]; })};
  var b = new Blob([JSON.stringify(out, null, 1)], {type: "application/json"});
  var x = document.createElement("a"); x.href = URL.createObjectURL(b); x.download = "__T___val_eyes_gt.json"; x.click();
}
document.onkeydown = function(e){ var c = e.key.toLowerCase();
  if (c === "x") invisible(); else if (c === "n") noface(); else if (c === "z") redo();
  else if (e.key === "Tab"){ e.preventDefault(); nextCat(1); }
  else if (c === "a" || e.key === "ArrowLeft") goPage(-1); else if (c === "d" || e.key === "ArrowRight") goPage(1); };
window.onresize = function(){ layout(); draw(); };
pg = 0; while (pg < PAGES.length - 1 && pageDone(pg)) pg++;
loadPage();
</script></body></html>"""
out = os.path.join(ROOT, "outputs", f"annotate_{SPECIES}_val.html")
open(out, "w").write(HTML.replace("__PAGES__", json.dumps(pages)).replace("__T__", SPECIES).replace("__ZH__", ZH))
os.makedirs(os.path.join(ROOT, "data/gt"), exist_ok=True)
print("->", os.path.abspath(out), f"{os.path.getsize(out) / 1e6:.1f} MB")
