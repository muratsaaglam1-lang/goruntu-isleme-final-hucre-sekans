"""Sınıf analizi ve öznitelik seçimi (yönerge sayfa 7).

Sıra: temizleme -> ayrışma (Fisher, Cohen d) -> tekrar azaltma (Spearman) -> ölçekleme.
Bütün istatistikler yalnızca geliştirme (dev) verisinden hesaplanır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def clean(df: pd.DataFrame, cols: list[str], dev_mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sonsuz -> eksik; dev'de tamamen eksik/sabit sütunları işaretle; kalanları dev medyanıyla doldur.

    Dönüş: (doldurulmuş tablo [yalnız geçerli sütunlar], sütun bilgisi tablosu)
    """
    X = df[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    dev = X[dev_mask]
    info = []
    valid = []
    for c in cols:
        s = dev[c]
        all_nan = bool(s.isna().all())
        constant = (not all_nan) and s.dropna().nunique() <= 1
        info.append(dict(feature=c, dev_missing=int(s.isna().sum()), total_missing=int(X[c].isna().sum()),
                         all_missing_dev=int(all_nan), constant_dev=int(constant),
                         dev_median=float(s.median()) if not all_nan else np.nan))
        if not all_nan and not constant:
            valid.append(c)
    info = pd.DataFrame(info)
    med = info.set_index("feature").dev_median
    Xf = X[valid].fillna(med[valid])
    return Xf, info


def class_stats(X: pd.DataFrame, y: pd.Series, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Sınıf başına geçerli örnek sayısı, ortalama, örnek std (ddof=1) ve medyan.

    ``raw`` verilirse geçerli örnek sayısı ve betimsel değerler doldurma öncesi veriden alınır.
    """
    src = raw if raw is not None else X
    rows = []
    for c in X.columns:
        r = {"feature": c}
        for k in (0, 1):
            s = src.loc[y == k, c].replace([np.inf, -np.inf], np.nan).dropna()
            r[f"n{k}"] = int(len(s))
            r[f"mean{k}"] = float(s.mean()) if len(s) else np.nan
            r[f"sd{k}"] = float(s.std(ddof=1)) if len(s) > 1 else np.nan
            r[f"median{k}"] = float(s.median()) if len(s) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def separation(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Fisher puanı ve Cohen d (doldurulmuş dev verisinde, ddof=1)."""
    rows = []
    for c in X.columns:
        a, b = X.loc[y == 0, c], X.loc[y == 1, c]
        n0, n1 = len(a), len(b)
        m0, m1 = a.mean(), b.mean()
        s0, s1 = a.std(ddof=1), b.std(ddof=1)
        fisher = (m1 - m0) ** 2 / (s1 ** 2 + s0 ** 2 + C.EPS)
        sp = np.sqrt(((n0 - 1) * s0 ** 2 + (n1 - 1) * s1 ** 2) / (n0 + n1 - 2))
        d = (m1 - m0) / sp if sp > 0 else np.nan
        rows.append(dict(feature=c, mu0=m0, mu1=m1, s0=s0, s1=s1, fisher=fisher, cohen_d=d))
    out = pd.DataFrame(rows).sort_values("fisher", ascending=False, kind="stable")
    out["fisher_rank"] = np.arange(1, len(out) + 1)
    return out.reset_index(drop=True)


def select(X: pd.DataFrame, sep: pd.DataFrame, limit: float = C.SPEARMAN_LIMIT) -> pd.DataFrame:
    """Fisher sırasında ilerle; seçilmiş bir özellikle |Spearman| >= limit olanı sona ertele.

    Dönüş: seçim sırası (selection_order), ertelenip ertelenmediği ve sebep olan özellik.
    """
    rho = X.corr(method="spearman").abs()
    chosen, deferred = [], []
    for c in sep.feature:
        hit = [s for s in chosen if rho.loc[c, s] >= limit]
        if hit:
            deferred.append((c, hit[0], float(rho.loc[c, hit[0]])))
        else:
            chosen.append(c)
    rows = [dict(feature=c, selection_order=i + 1, deferred=0, redundant_with="", rho=np.nan)
            for i, c in enumerate(chosen)]
    for k, (c, w, r) in enumerate(deferred):
        rows.append(dict(feature=c, selection_order=len(chosen) + k + 1, deferred=1,
                         redundant_with=w, rho=r))
    return pd.DataFrame(rows)


def top_k(order: pd.DataFrame, k: int) -> tuple[list[str], int]:
    """İlk k özellik; ertelenmişlerden geri eklenenlerin sayısı da döner."""
    o = order.sort_values("selection_order").head(k)
    return list(o.feature), int(o.deferred.sum())


class Scaler:
    """Geliştirme ortalaması ve std (ddof=0) ile z puanı."""

    def __init__(self, Xdev: pd.DataFrame):
        self.mu = Xdev.mean()
        self.sd = Xdev.std(ddof=0).replace(0, np.nan)

    def __call__(self, X: pd.DataFrame) -> pd.DataFrame:
        return (X - self.mu[X.columns]) / self.sd[X.columns]


def frame_summary(cells: pd.DataFrame, feats: list[str], keys: list[str]) -> pd.DataFrame:
    """Karedeki her öznitelik için ortalama, popülasyon std (ddof=0) ve medyan (24 x 3 = 72)."""
    g = cells.groupby(keys, sort=True)
    parts = []
    for f in feats:
        s = cells[f].replace([np.inf, -np.inf], np.nan)
        gg = s.groupby([cells[k] for k in keys])
        parts.append(pd.DataFrame({f"{f}__mean": gg.mean(), f"{f}__std": gg.std(ddof=0),
                                   f"{f}__median": gg.median()}))
    out = pd.concat(parts, axis=1)
    out["n_nuclei"] = g.size()
    return out.reset_index()
