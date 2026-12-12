"""資料洩漏檢查: 評估集影像是否出現在 pose 模型的訓練資料 (AP-10K split1 train/val) 中
方法: 感知雜湊 pHash (32x32 灰階 DCT 取左上 8x8, 與中位數比較) + dHash (9x8 水平梯度), 各 64-bit
      兩者 Hamming 距離皆 <= TH 視為疑似重複 (對縮放 / 重新壓縮穩健; 對大幅裁切不穩健)
用法: python tools/dedup_check.py <query_dir> <ref_dir> [out.csv]
"""
import os, sys, glob
import numpy as np, cv2
from tqdm import tqdm

TH = 10
EXT = (".jpg", ".jpeg", ".png")


def hashes(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    d = cv2.dct(cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].flatten()
    ph = d > np.median(d[1:])                                   # 排除 DC 項
    s = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    dh = (s[:, 1:] > s[:, :-1]).flatten()
    return np.packbits(ph), np.packbits(dh)


def load(root, desc):
    files = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True) if p.lower().endswith(EXT))
    H, keep = [], []
    for p in tqdm(files, desc=desc, unit="img", dynamic_ncols=True):
        h = hashes(p)
        if h is not None:
            H.append(np.concatenate(h)); keep.append(p)
    return keep, np.stack(H)


def hamming(a, B):
    return np.unpackbits(np.bitwise_xor(a[None], B), axis=1)


if __name__ == "__main__":
    qdir, rdir = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else None
    qf, Q = load(qdir, "hash query")
    rf, R = load(rdir, "hash reference")
    rows = []
    for i in tqdm(range(len(qf)), desc="match", unit="img", dynamic_ncols=True):
        bits = hamming(Q[i], R)
        dp, dd = bits[:, :64].sum(1), bits[:, 64:].sum(1)
        j = int(np.argmin(dp + dd))
        rows.append((qf[i], rf[j], int(dp[j]), int(dd[j]), bool(dp[j] <= TH and dd[j] <= TH)))
    dup = [r for r in rows if r[4]]
    print(f"\nquery {len(qf)} 張 vs reference {len(rf)} 張: 疑似重複 {len(dup)} 張 (pHash 與 dHash 皆 ≤ {TH} bits)")
    dist = np.array([r[2] + r[3] for r in rows])
    print("最近鄰 (pHash+dHash) 距離分布: min/p5/p50 =", dist.min(), np.percentile(dist, 5), np.median(dist))
    for r in sorted(dup, key=lambda r: r[2] + r[3])[:20]:
        print(f"  {os.path.relpath(r[0], qdir)}  <->  {os.path.relpath(r[1], rdir)}   pHash={r[2]} dHash={r[3]}")
    if out:
        import csv
        with open(out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["query", "nearest_ref", "phash_dist", "dhash_dist", "duplicate"]); w.writerows(rows)
        print("->", out)
