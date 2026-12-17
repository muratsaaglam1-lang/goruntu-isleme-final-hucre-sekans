"""Segmentasyon, sayım ve nesne eşleştirme ölçütleri (yönerge sayfa 4, 9)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

NA = float("nan")


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else NA


def pixel_metrics(pred: np.ndarray, ref: np.ndarray, ignore: np.ndarray | None = None) -> dict:
    """Ön plan pozitif. ``ignore`` True olan pikseller değerlendirmeye katılmaz."""
    p = pred > 0
    r = ref > 0
    if ignore is not None:
        valid = ~ignore
        p, r = p & valid, r & valid
    tp = int(np.count_nonzero(p & r))
    fp = int(np.count_nonzero(p & ~r))
    fn = int(np.count_nonzero(~p & r))
    return {"TP": tp, "FP": fp, "FN": fn,
            "dice": _ratio(2 * tp, 2 * tp + fp + fn), "iou": _ratio(tp, tp + fp + fn),
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn)}


def count_summary(err: pd.Series) -> dict:
    e = err.dropna().astype(float)
    n = len(e)
    if n == 0:
        return {"n": 0, "MAE": NA, "RMSE": NA, "bias": NA, "exact": NA}
    return {"n": n, "MAE": float(e.abs().mean()), "RMSE": math.sqrt(float((e ** 2).mean())),
            "bias": float(e.mean()), "exact": float((e == 0).mean())}


def contingency(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """İki etiket görüntüsünde örtüşen (a_id, b_id) çiftleri ve piksel sayıları."""
    m = (a > 0) & (b > 0)
    pairs = np.stack([a[m], b[m]], 1).astype(np.int64)
    if len(pairs) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
    key = pairs[:, 0] * (int(b.max()) + 1) + pairs[:, 1]
    u, cnt = np.unique(key, return_counts=True)
    return u // (int(b.max()) + 1), u % (int(b.max()) + 1), cnt


def match_iou(pred: np.ndarray, ref: np.ndarray, thr: float = 0.5) -> list[tuple[int, int, float]]:
    """IoU >= thr çiftlerini en yüksek IoU'dan başlayarak bire bir eşleştirir."""
    pa, rb, inter = contingency(pred, ref)
    if len(pa) == 0:
        return []
    ap = np.bincount(pred.ravel())
    ar = np.bincount(ref.ravel())
    iou = inter / (ap[pa] + ar[rb] - inter)
    order = np.argsort(-iou, kind="stable")
    used_p, used_r, out = set(), set(), []
    for k in order:
        if iou[k] < thr:
            break
        i, j = int(pa[k]), int(rb[k])
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        out.append((i, j, float(iou[k])))
    return out


def object_errors(lab: np.ndarray, tra: np.ndarray, st: np.ndarray) -> dict:
    """Nesne düzeyi hata türleri.

    - kaçırılan: hiçbir tahmin nesnesine düşmeyen TRA işareti
    - fazladan (YP): hiçbir TRA işareti içermeyen tahmin nesnesi
    - birleşmiş: iki veya daha fazla TRA işaretinin her birinin alanının >= %50'sini
      içeren tahmin nesnesi (işaretler disk biçimindedir; komşu işarete yalnızca
      kenardan değmek birleşme sayılmaz)
    - parçalanmış: TRA işaretli bir ST çekirdeğinin, alanının >= %50'si içinde kalan
      iki veya daha fazla tahmin nesnesine bölünmesi
    """
    pids = [int(i) for i in np.unique(lab) if i > 0]
    tids = [int(i) for i in np.unique(tra) if i > 0]
    pa, tb, tin = contingency(lab, tra)
    area_t = np.bincount(tra.ravel())
    markers_in = {p: set() for p in pids}
    majority_in = {p: set() for p in pids}
    for i, j, n in zip(pa, tb, tin):
        markers_in[int(i)].add(int(j))
        if n >= 0.5 * area_t[j]:
            majority_in[int(i)].add(int(j))
    covered = set(int(j) for j in tb)
    fp = [p for p in pids if len(markers_in[p]) == 0]
    merged = [p for p in pids if len(majority_in[p]) >= 2]
    markers_in = majority_in
    missed = [t for t in tids if t not in covered]
    # parçalanma
    split = 0
    pa2, sb, inter = contingency(lab, st)
    area_p = np.bincount(lab.ravel())
    st_with_marker = set(int(s) for s in np.unique(st[tra > 0]) if s > 0)
    from collections import defaultdict
    parts = defaultdict(int)
    for i, s, n in zip(pa2, sb, inter):
        if int(s) in st_with_marker and n >= 0.5 * area_p[i]:
            parts[int(s)] += 1
    split = sum(1 for v in parts.values() if v >= 2)
    return {"n_pred": len(pids), "n_ref": len(tids), "missed": len(missed), "false_pos": len(fp),
            "merged_objs": len(merged), "merged_cells": sum(len(markers_in[p]) for p in merged),
            "split_cells": split, "fp_ids": fp, "merged_ids": merged, "missed_ids": missed}


def match_markers(lab: np.ndarray, tra: np.ndarray) -> dict[int, int]:
    """TRA işaretlerini en fazla örtüştükleri tahmin nesnesiyle bire bir eşleştirir.

    Dönüş: {iz kimliği: nesne kimliği}. Çakışmada en büyük örtüşme önce atanır.
    """
    pa, tb, inter = contingency(lab, tra)
    order = np.argsort(-inter, kind="stable")
    used_p, used_t, out = set(), set(), {}
    for k in order:
        i, j = int(pa[k]), int(tb[k])
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        out[j] = i
    return out
