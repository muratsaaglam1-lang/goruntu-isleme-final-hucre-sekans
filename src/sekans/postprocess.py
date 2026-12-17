"""İkili maskeden tek tek çekirdeklere: A ve B için ortak son işlem (yönerge sayfa 4).

Adımlar (birleşmiş tam karede):
  1. Temizleme: delik doldurma, alan eşiğinin altındaki küçük bileşenleri giderme.
  2. Ayırma: 8 komşuluklu bağlı bileşenler; isteğe bağlı uzaklık dönüşümü + h-maksimum
     işaretçili watershed.
  3. Nesne kuralı: alan >= MIN_AREA, kenara değen nesneler çıkarılır; isteğe bağlı doluluk
     (solidity) alt sınırı. Kurallar her iki yönteme aynen uygulanır.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation
from skimage.morphology import h_maxima

from . import config as C

DEFAULT = {"fill_holes": True, "min_area": C.MIN_AREA, "watershed": False, "ws_sigma": 2.0,
           "ws_h": 3.0, "min_solidity": None, "clear_border": C.CLEAR_BORDER}


def label8(mask: np.ndarray) -> np.ndarray:
    return measure.label(mask, connectivity=2).astype(np.int32)  # connectivity=2 -> 8 komşuluk


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    lab = label8(mask)
    if lab.max() == 0:
        return mask.astype(bool)
    areas = np.bincount(lab.ravel())
    keep = areas >= min_area
    keep[0] = False
    return keep[lab]


def watershed_split(mask: np.ndarray, sigma: float, h: float) -> np.ndarray:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    if sigma > 0:
        dist = ndi.gaussian_filter(dist, sigma)
    markers, _ = ndi.label(h_maxima(dist, h))
    lab = segmentation.watershed(-dist, markers, mask=mask, connectivity=2)
    # işaretçi düşmeyen bileşenler watershed'de kaybolmasın
    lost = mask & (lab == 0)
    if lost.any():
        extra = label8(lost)
        extra[extra > 0] += lab.max()
        lab = np.where(lost, extra, lab)
    return lab.astype(np.int32)


def relabel(lab: np.ndarray) -> np.ndarray:
    _, inv = np.unique(lab, return_inverse=True)
    return inv.reshape(lab.shape).astype(np.int32)


def objects(mask_pre: np.ndarray, params: dict | None = None) -> tuple[np.ndarray, dict]:
    """Son işlem: ikili maske -> etiketli çekirdekler. Dönüş: (etiket, kayıt bilgisi)."""
    p = {**DEFAULT, **(params or {})}
    t0 = time.perf_counter()
    m = mask_pre.astype(bool)
    if p["fill_holes"]:
        m = ndi.binary_fill_holes(m)
    m = remove_small(m, p["min_area"])
    lab = watershed_split(m, p["ws_sigma"], p["ws_h"]) if p["watershed"] else label8(m)
    info = {"n_components": int(label8(m).max()), "removed_small": 0, "removed_border": 0,
            "removed_shape": 0}
    if lab.max():
        props = measure.regionprops(lab)
        H, W = lab.shape
        keep = np.zeros(lab.max() + 1, bool)
        for r in props:
            r0, c0, r1, c1 = r.bbox
            if r.area < p["min_area"]:
                info["removed_small"] += 1
                continue
            if p["clear_border"] and (r0 == 0 or c0 == 0 or r1 == H or c1 == W):
                info["removed_border"] += 1
                continue
            if p["min_solidity"] is not None and r.solidity < p["min_solidity"]:
                info["removed_shape"] += 1
                continue
            keep[r.label] = True
        lab = relabel(np.where(keep[lab], lab, 0))
    info["n_objects"] = int(lab.max())
    info["time_s"] = time.perf_counter() - t0
    return lab, info


def marker_survival(mask_pre: np.ndarray, lab: np.ndarray, tra: np.ndarray) -> dict:
    """Gerçek çekirdek kaybı kontrolü: TRA işaretlerinin son işlem öncesi/sonrası kapsanması."""
    ids = [int(i) for i in np.unique(tra) if i > 0]
    pre = post = 0
    for i in ids:
        m = tra == i
        pre += bool(np.any(mask_pre[m]))
        post += bool(np.any(lab[m] > 0))
    return {"tra": len(ids), "covered_pre": pre, "covered_post": post, "lost": pre - post}
