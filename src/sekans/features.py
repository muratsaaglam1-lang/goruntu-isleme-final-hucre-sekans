"""Her çekirdek için 24 öznitelik ve D15 çekirdek içi normalize doku (yönerge sayfa 5-6, 18).

Ortak kurallar:
- Yoğunluk ölçüleri ham görüntüde yalnızca çekirdek maskesi içindeki piksellerden, kayan noktalı
  değerlerle hesaplanır. Kırpılmış kutunun arka planı katılmaz.
- std için ddof=0; çarpıklık ve basıklıkta SciPy bias=False, basıklıkta fisher=True.
- Entropi: [lo, hi] ortak aralığında 256 eşit kutu, sıfır olasılıklar atlanır, bit cinsinden.
- Şekil: 8 komşuluklu etiket, skimage regionprops perimeter, dairesellik = 4πA/P²,
  eksen oranı = büyük eksen / küçük eksen; sıfır paydada NA.
- GLCM: yalnızca iki ucu da çekirdek içinde olan piksel çiftleri; simetrik, toplamı 1;
  0°, 45°, 90°, 135° ayrı hesaplanıp geçerli yönler üzerinden eşit ağırlıkla ortalanır.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from skimage import measure

from . import config as C

NA = np.nan
OFFSETS = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}  # (dr, dc) birim yönleri


# ---------------------------------------------------------------------------
# Birinci derece yoğunluk
# ---------------------------------------------------------------------------
def first_order(v: np.ndarray, lo: float, hi: float, bins: int = C.HIST_BINS) -> dict:
    v = v.astype(np.float64)
    n = v.size
    out = {k: NA for k in C.FIRST_ORDER}
    if n == 0:
        return out
    out.update(mean=float(v.mean()), median=float(np.median(v)), std=float(v.std(ddof=0)),
               min=float(v.min()), max=float(v.max()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if n >= 3 and v.max() > v.min():
            out["skewness"] = float(stats.skew(v, bias=False))
        if n >= 4 and v.max() > v.min():
            out["kurtosis"] = float(stats.kurtosis(v, fisher=True, bias=False))
    h, _ = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    p = h[h > 0] / n
    out["entropy"] = float(-(p * np.log2(p)).sum())
    return out


# ---------------------------------------------------------------------------
# Şekil
# ---------------------------------------------------------------------------
def shape(r) -> dict:
    a = float(r.area)
    per = float(r.perimeter)
    maj = float(r.axis_major_length)
    mnr = float(r.axis_minor_length)
    return {"area": a, "perimeter": per,
            "circularity": 4 * np.pi * a / per ** 2 if per > 0 else NA,
            "eccentricity": float(r.eccentricity), "solidity": float(r.solidity),
            "major_axis": maj, "minor_axis": mnr, "axis_ratio": maj / mnr if mnr > 0 else NA}


# ---------------------------------------------------------------------------
# İkinci derece doku (GLCM)
# ---------------------------------------------------------------------------
def quantize(x01: np.ndarray, levels: int) -> np.ndarray:
    """q = min(L - 1, floor(L * x)), x in [0, 1]."""
    return np.minimum(levels - 1, np.floor(levels * x01)).astype(np.int64)


def glcm_matrix(q: np.ndarray, valid: np.ndarray, levels: int, dr: int, dc: int) -> np.ndarray:
    H, W = q.shape
    r0, r1 = max(0, -dr), min(H, H - dr)
    c0, c1 = max(0, -dc), min(W, W - dc)
    a, va = q[r0:r1, c0:c1], valid[r0:r1, c0:c1]
    b, vb = q[r0 + dr:r1 + dr, c0 + dc:c1 + dc], valid[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    ok = va & vb
    M = np.bincount(a[ok] * levels + b[ok], minlength=levels * levels).reshape(levels, levels)
    return (M + M.T).astype(np.float64)


def glcm_props(P: np.ndarray) -> dict:
    L = P.shape[0]
    i, j = np.indices((L, L))
    d = i - j
    asm = float((P ** 2).sum())
    mu_i, mu_j = float((i * P).sum()), float((j * P).sum())
    si = np.sqrt(float((((i - mu_i) ** 2) * P).sum()))
    sj = np.sqrt(float((((j - mu_j) ** 2) * P).sum()))
    corr = float((((i - mu_i) * (j - mu_j)) * P).sum() / (si * sj)) if si > 1e-12 and sj > 1e-12 else NA
    nz = P[P > 0]
    return {"contrast": float((P * d ** 2).sum()), "dissimilarity": float((P * np.abs(d)).sum()),
            "homogeneity": float((P / (1.0 + d ** 2)).sum()), "energy": float(np.sqrt(asm)),
            "asm": asm, "correlation": corr, "joint_entropy": float(-(nz * np.log2(nz)).sum()),
            "max_prob": float(P.max())}


def texture(q: np.ndarray, valid: np.ndarray, levels: int, distance: int,
            angles=C.GLCM_ANGLES) -> tuple[dict, int, int]:
    """Geçerli yönler üzerinden ortalanmış 8 doku ölçüsü, geçerli yön sayısı, çift sayısı."""
    per = []
    pairs = 0
    for ang in angles:
        dr, dc = OFFSETS[ang]
        M = glcm_matrix(q, valid, levels, dr * distance, dc * distance)
        s = M.sum()
        if s == 0:
            continue
        pairs += int(s // 2)
        per.append(glcm_props(M / s))
    out = {}
    for k in C.TEXTURE:
        vals = [p[k] for p in per if not np.isnan(p[k])]
        out[k] = float(np.mean(vals)) if vals else NA
    return out, len(per), pairs


# ---------------------------------------------------------------------------
# Kare düzeyinde çekirdek tablosu
# ---------------------------------------------------------------------------
def nucleus_table(img: np.ndarray, lab: np.ndarray, lo: float, hi: float,
                  levels: int = C.GLCM_LEVELS, distance: int = C.GLCM_DISTANCE,
                  with_shape: bool = True, with_d15: bool = True) -> list[dict]:
    """Bir karedeki tüm çekirdekler için öznitelik satırları.

    img: yoğunluk görüntüsü (ham ya da ön işlenmiş), lo/hi: histogram ve GLCM ortak aralığı.
    """
    rows = []
    imgf = img.astype(np.float64)
    for r in measure.regionprops(lab):
        sl = r.slice
        m = lab[sl] == r.label
        crop = imgf[sl]
        v = crop[m]
        row = {"obj_id": int(r.label), "cy": float(r.centroid[0]), "cx": float(r.centroid[1]),
               "bbox": "{} {} {} {}".format(*r.bbox)}
        row.update(first_order(v, lo, hi))
        if with_shape:
            row.update(shape(r))
        x01 = (np.clip(crop, lo, hi) - lo) / (hi - lo)
        tex, nang, npairs = texture(quantize(x01, levels), m, levels, distance)
        row.update(tex)
        row["glcm_angles"] = nang
        row["glcm_pairs"] = npairs
        if with_d15:
            mn, mx = float(v.min()), float(v.max())
            row["d15_m"], row["d15_M"] = mn, mx
            if mx > mn:
                xn = np.clip((crop - mn) / (mx - mn), 0, 1)
                t15, _, _ = texture(quantize(xn, 32), m, 32, 1)
                row.update({f"n_{k}": t15[k] for k in C.TEXTURE})
                row["d15_constant"] = 0
            else:
                row.update({f"n_{k}": NA for k in C.TEXTURE})
                row["d15_constant"] = 1
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# D07 ön işleme sürümleri (yönerge sayfa 6)
# ---------------------------------------------------------------------------
def minmax_frame(img: np.ndarray) -> tuple[np.ndarray, bool]:
    x = img.astype(np.float64)
    mn, mx = x.min(), x.max()
    if mx == mn:
        return np.zeros_like(x), True
    return (x - mn) / (mx - mn), False


def clahe_frame(img: np.ndarray) -> tuple[np.ndarray, bool]:
    import cv2
    x, const = minmax_frame(img)
    u8 = np.rint(x * 255).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=C.CLAHE_TILE).apply(u8)
    return cl.astype(np.float64) / 255.0, const
