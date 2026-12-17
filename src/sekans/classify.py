"""Karar kuralları ve sınıflandırma ölçütleri (yönerge sayfa 8, 9, 19)."""
from __future__ import annotations

import numpy as np
import pandas as pd

NO_DECISION = -1


def centroids(Z: pd.DataFrame, y: pd.Series) -> np.ndarray:
    return np.vstack([Z[y == 0].mean().values, Z[y == 1].mean().values])


def nearest_centroid(cent: np.ndarray, Z: pd.DataFrame) -> pd.DataFrame:
    """Öklid uzaklığı küçük olan sınıf; eşitlikte sınıf 0."""
    X = Z.values
    d0 = np.sqrt(((X - cent[0]) ** 2).sum(1))
    d1 = np.sqrt(((X - cent[1]) ** 2).sum(1))
    pred = np.where(d1 < d0, 1, 0)
    return pd.DataFrame({"pred": pred, "d0": d0, "d1": d1}, index=Z.index)


def threshold_rule(x_dev: pd.Series, y_dev: pd.Series, x: pd.Series) -> tuple[pd.DataFrame, dict]:
    """D11: eşik iki geliştirme sınıf ortalamasının ortasında; yüksek değerin sınıfı ortalamalardan."""
    m0, m1 = float(x_dev[y_dev == 0].mean()), float(x_dev[y_dev == 1].mean())
    thr = (m0 + m1) / 2
    high = 1 if m1 > m0 else 0
    pred = np.where(x > thr, high, 1 - high)
    pred = np.where(x == thr, 0, pred)  # eşitlikte sınıf 0
    return (pd.DataFrame({"pred": pred, "d0": np.abs(x - m0), "d1": np.abs(x - m1)}, index=x.index),
            {"threshold": thr, "mu0": m0, "mu1": m1, "high_class": high})


def vote(group: pd.DataFrame) -> dict:
    """Kare kararı: çoğunluk oyu; eşitlikte ortalama merkez uzaklığı küçük sınıf; o da eşitse 0."""
    n1 = int((group.pred == 1).sum())
    n0 = int((group.pred == 0).sum())
    md0, md1 = float(group.d0.mean()), float(group.d1.mean())
    if n0 + n1 == 0:
        return dict(n0=0, n1=0, mean_d0=np.nan, mean_d1=np.nan, pred=NO_DECISION, reason="karar yok")
    if n1 > n0:
        return dict(n0=n0, n1=n1, mean_d0=md0, mean_d1=md1, pred=1, reason="sınıf 1 çoğunlukta")
    if n0 > n1:
        return dict(n0=n0, n1=n1, mean_d0=md0, mean_d1=md1, pred=0, reason="sınıf 0 çoğunlukta")
    if md1 < md0:
        return dict(n0=n0, n1=n1, mean_d0=md0, mean_d1=md1, pred=1,
                    reason="oy eşit; sınıf 1 merkezine ortalama uzaklık küçük")
    if md0 < md1:
        return dict(n0=n0, n1=n1, mean_d0=md0, mean_d1=md1, pred=0,
                    reason="oy eşit; sınıf 0 merkezine ortalama uzaklık küçük")
    return dict(n0=n0, n1=n1, mean_d0=md0, mean_d1=md1, pred=0, reason="ikinci eşitlikte sınıf 0")


def frame_votes(nuc_pred: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """frames: split.csv'den gelen kare listesi (sequence, frame, split, label).

    Hiç geçerli çekirdeği olmayan kare 'karar yok' olur; eşit oy kuralına girmez.
    """
    rows = []
    grouped = {k: g for k, g in nuc_pred.groupby(["sequence", "frame"])}
    for r in frames.itertuples():
        g = grouped.get((r.sequence, r.frame))
        v = vote(g) if g is not None else vote(pd.DataFrame({"pred": [], "d0": [], "d1": []}))
        rows.append(dict(sequence=r.sequence, frame=r.frame, split=r.split, y_true=r.label, **v))
    return pd.DataFrame(rows)


def metrics(y_true, y_pred) -> dict:
    """Sınıf 1 pozitif. 'Karar yok' (-1) doğrulukta hata, kendi sınıfının duyarlılığında kaçırılmış."""
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred, int)
    n = len(y_true)
    decided = y_pred != NO_DECISION
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    nd0 = int(((y_true == 0) & ~decided).sum())
    nd1 = int(((y_true == 1) & ~decided).sum())
    n0, n1 = int((y_true == 0).sum()), int((y_true == 1).sum())
    rec1 = tp / n1 if n1 else np.nan
    rec0 = tn / n0 if n0 else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = 2 * prec * rec1 / (prec + rec1) if (prec == prec and rec1 == rec1 and prec + rec1 > 0) else np.nan
    bal = np.nanmean([rec0, rec1]) if (n0 and n1) else np.nan
    return {"n": n, "n0": n0, "n1": n1, "accuracy": (tp + tn) / n if n else np.nan,
            "balanced_accuracy": bal, "precision": prec, "recall": rec1, "specificity": rec0,
            "f1": f1, "coverage": float(decided.mean()) if n else np.nan,
            "cm_00": tn, "cm_01": fp, "cm_0x": nd0, "cm_10": fn, "cm_11": tp, "cm_1x": nd1}
