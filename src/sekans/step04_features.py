"""Adım 04: çekirdek öznitelikleri, D07 ön işleme sürümleri, GT nesneleri ve GLCM deneyi.

Aynı öznitelik fonksiyonları A ve B maskelerine aynen uygulanır (yönerge sayfa 6).
Kimlik alanları (yöntem, sekans, kare, nesne) öznitelik matrisine katılmaz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import features as F
from . import step03_segment as S3

ID_COLS = ["method", "sequence", "frame", "split", "label", "obj_id"]


def common_range() -> tuple[float, float]:
    sp = D.load_split()
    dev = sp[sp.split == "dev"]
    return float(dev.int_min.min()), float(dev.int_max.max())


def extract(version: str = "raw") -> pd.DataFrame:
    """version: raw | minmax | clahe. Ham sürüm D15 dokusunu da içerir."""
    lo, hi = common_range() if version == "raw" else (0.0, 1.0)
    fr = S3.frames()
    rows = []
    for m in S3.METHODS:
        labels = S3.load_labels(m)
        for r in fr.itertuples():
            img = D.read_raw(r.sequence, r.frame)
            flag = False
            if version == "minmax":
                img, flag = F.minmax_frame(img)
            elif version == "clahe":
                img, flag = F.clahe_frame(img)
            lab = labels[S3._k(r.sequence, r.frame)]
            for row in F.nucleus_table(img, lab, lo, hi, with_shape=(version == "raw"),
                                       with_d15=(version == "raw")):
                rows.append(dict(method=m, sequence=r.sequence, frame=r.frame, split=r.split,
                                 label=r.label, **row, constant_frame=int(flag)))
    df = pd.DataFrame(rows)
    df.insert(0, "preprocessing", version)
    return df


def gt_cells() -> pd.DataFrame:
    """GT/SEG nesnelerinin aynı fonksiyonlarla öznitelikleri (kontrol 3 ve B1 için).

    Kısmi anotasyonlu karelerde yalnızca etiketli (kapsamı doğrulanmış) çekirdekler kullanılır.
    Kenara değen GT nesneleri, A ve B'deki kuralla tutarlı olarak dışarıda bırakılır.
    """
    lo, hi = common_range()
    sp = D.load_split()
    rows = []
    for r in sp[(sp.has_gt_seg == 1) & (sp.split != "buffer")].itertuples():
        gt = D.read_gt(r.sequence, r.frame).astype(np.int32)
        H, W = gt.shape
        edge = set(np.unique(np.concatenate([gt[0], gt[-1], gt[:, 0], gt[:, -1]])))
        gt = np.where(np.isin(gt, list(edge - {0})), 0, gt)
        img = D.read_raw(r.sequence, r.frame)
        for row in F.nucleus_table(img, gt, lo, hi):
            rows.append(dict(method="GT", sequence=r.sequence, frame=r.frame, split=r.split,
                             label=r.label, **row))
    return pd.DataFrame(rows)


def glcm_experiment() -> tuple[pd.DataFrame, pd.DataFrame]:
    """16/32 gri düzey x 1/2 piksel; dev'den sekans başına 5 karelik seed'li alt küme."""
    rng = np.random.default_rng(C.SEED)
    sp = D.load_split()
    subset = []
    for seq in C.SEQUENCES:
        fr = sorted(sp[(sp.sequence == seq) & (sp.split == "dev")].frame)
        subset += [(seq, int(t)) for t in sorted(rng.choice(fr, C.GLCM_SUBSET_PER_SEQ, replace=False))]
    lo, hi = common_range()
    rows = []
    for m in S3.METHODS:
        labels = S3.load_labels(m)
        for seq, t in subset:
            img = D.read_raw(seq, t)
            lab = labels[S3._k(seq, t)]
            from skimage import measure
            for rp in measure.regionprops(lab):
                sl = rp.slice
                msk = lab[sl] == rp.label
                x01 = (np.clip(img[sl].astype(float), lo, hi) - lo) / (hi - lo)
                for L, d in C.GLCM_GRID:
                    tex, nang, npairs = F.texture(F.quantize(x01, L), msk, L, d)
                    rows.append(dict(method=m, sequence=seq, frame=t, label=C.CLASS_OF[seq],
                                     obj_id=rp.label, L=L, d=d, angles=nang, pairs=npairs, **tex))
    df = pd.DataFrame(rows)
    summ = []
    for (m, L, d), g in df.groupby(["method", "L", "d"]):
        usable = g[C.TEXTURE].notna().all(axis=1)
        r = dict(method=m, L=L, d=d, objects=len(g), usable_objects=int(usable.sum()),
                 na_correlation=int(g.correlation.isna().sum()))
        for f in ("contrast", "homogeneity"):
            a, b = g.loc[g.label == 0, f].dropna(), g.loc[g.label == 1, f].dropna()
            r[f"{f}_01"] = a.mean()
            r[f"{f}_02"] = b.mean()
            r[f"{f}_fisher"] = (b.mean() - a.mean()) ** 2 / (a.var(ddof=1) + b.var(ddof=1) + C.EPS)
        summ.append(r)
    summ = pd.DataFrame(summ)
    df.to_csv(C.OUT_DIR / "glcm_experiment_objects.csv", index=False)
    summ.to_csv(C.OUT_DIR / "glcm_experiment.csv", index=False)
    pd.DataFrame(subset, columns=["sequence", "frame"]).to_csv(C.OUT_DIR / "glcm_subset.csv", index=False)
    return summ, df


def run(verbose: bool = True) -> dict:
    raw = extract("raw")
    raw.to_csv(C.OUT_DIR / "cells.csv", index=False)
    pre = pd.concat([extract("minmax"), extract("clahe")], ignore_index=True)
    pre.to_csv(C.OUT_DIR / "cells_preprocessing.csv", index=False)
    gt = gt_cells()
    gt.to_csv(C.OUT_DIR / "cells_gt.csv", index=False)
    glcm, _ = glcm_experiment()
    if verbose:
        print(raw.groupby(["method", "sequence", "split"]).size().unstack())
        print("GT nesneleri:\n", gt.groupby(["sequence", "split"]).size())
        print(glcm.round(3).to_string(index=False))
    return {"cells": raw, "pre": pre, "gt": gt, "glcm": glcm}


def load_cells(name: str = "cells") -> pd.DataFrame:
    return pd.read_csv(C.OUT_DIR / f"{name}.csv", dtype={"sequence": str})
