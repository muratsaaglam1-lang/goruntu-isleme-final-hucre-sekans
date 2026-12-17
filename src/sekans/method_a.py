"""A yöntemi: vizedeki klasik segmentasyon (Pipeline B) ve gerekçeli değişiklik adayı.

Vize başlangıç noktası (final_pipeline.json, vize):
    Gaussian 9x9 -> log (görüntü başına p99.9 normalizasyonu) -> adaptif Gauss eşik
    (blok 151, C = -20) -> opening (elips 7) -> closing (elips 11) -> delik doldurma
Vizede kare filtreleme adımları (alan >= 300 px, kenar temizleme) pipeline'ın içindeydi.
Finalde bu adımlar A ve B'ye aynı biçimde uygulanan ortak son işleme taşınmıştır
(``postprocess.py``). Bu modül yalnızca ikili maskeyi üretir.

Değişiklik adayı (vize raporu, Bölüm 7, öneri a): mutlak ofset C = -20 yerine gürültüye
uyarlanan ofset C = -k * sigma_hat. sigma_hat, Gauss yerel ortalamadan farkın medyan mutlak
sapmasından (MAD) her kare için ayrı kestirilir. Parametre sekans etiketine bağlı değildir.
"""
from __future__ import annotations

import copy
import json
import time

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import config as C


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def log_transform(img: np.ndarray, p_high: float = 99.9) -> np.ndarray:
    """s = c*log(1+r); c görüntü başına p_high persentiline göre ayarlanır (vize)."""
    lg = np.log1p(img.astype(np.float32))
    hi = max(float(np.percentile(lg, p_high)), 1e-6)
    return _to_uint8(lg * 255.0 / hi)


def structuring_element(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def apply_morphology(mask: np.ndarray, ops: list[dict]) -> np.ndarray:
    m = mask.astype(np.uint8)
    codes = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE,
             "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE}
    for op in ops:
        if op["op"] == "fill_holes":
            m = ndi.binary_fill_holes(m).astype(np.uint8)
            continue
        m = cv2.morphologyEx(m, codes[op["op"]], structuring_element(int(op["size"])))
    return m.astype(bool)


def noise_sigma(x: np.ndarray, block: int) -> float:
    """Yerel Gauss ortalamadan farkın MAD tabanlı gürültü kestirimi (1.4826 * MAD)."""
    xf = x.astype(np.float32)
    local = cv2.GaussianBlur(xf, (block, block), 0)
    r = xf - local
    med = float(np.median(r))
    return 1.4826 * float(np.median(np.abs(r - med)))


def load_vize_config() -> dict:
    p = C.VIZE_DIR / "final_pipeline.json"
    with open(p, encoding="utf-8") as f:
        return json.load(f)["final_pipeline"]


VIZE_DEFAULT = {
    "name": "A0 (vize)",
    "intensity": {"method": "log", "p_high": 99.9},
    "filter": {"method": "gaussian", "ksize": 9},
    "order": "filter_first",
    "segmentation": {"method": "adaptive_gaussian", "block_size": 151, "C": -20},
    "morphology": [{"op": "open", "size": 7}, {"op": "close", "size": 11}, {"op": "fill_holes"}],
}


def noise_adaptive(k: float) -> dict:
    cfg = copy.deepcopy(VIZE_DEFAULT)
    cfg["name"] = f"A1 (C = -{k:g}·σ̂)"
    cfg["segmentation"] = {"method": "adaptive_gaussian_noise", "block_size": 151, "k": k}
    return cfg


def segment(img: np.ndarray, cfg: dict) -> tuple[np.ndarray, dict]:
    """Ham görüntüden ikili maske (son işlem öncesi) üretir."""
    k = int(cfg["filter"]["ksize"])
    x = cv2.GaussianBlur(img, (k, k), 0)                       # 1) Gaussian 9x9
    x = log_transform(x, cfg["intensity"].get("p_high", 99.9))  # 2) log dönüşümü
    s = cfg["segmentation"]
    b = int(s["block_size"])
    info: dict = {}
    if s["method"] == "adaptive_gaussian":
        c = float(s["C"])
    elif s["method"] == "adaptive_gaussian_noise":
        sig = noise_sigma(x, b)
        c = -float(s["k"]) * sig
        info["sigma_hat"] = sig
    else:
        raise ValueError(s["method"])
    info["C"] = c
    out = cv2.adaptiveThreshold(x, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, b, c)
    mask = apply_morphology(out > 0, cfg["morphology"])         # 3) open7 -> close11 -> fill
    return mask, info


def run(img: np.ndarray, cfg: dict) -> tuple[np.ndarray, float, dict]:
    t0 = time.perf_counter()
    mask, info = segment(img, cfg)
    return mask, time.perf_counter() - t0, info
