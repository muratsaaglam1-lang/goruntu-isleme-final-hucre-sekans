"""Adım 01: veri envanteri, zaman blokları, anotasyon kapsamı ve iz kesişimleri."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data as D


def run(verbose: bool = True) -> dict:
    C.ensure_dirs()
    inv = D.build_inventory()

    # GT kapsamı
    cov_rows, ignore = [], {}
    for r in inv[inv.has_gt_seg == 1].itertuples():
        c = D.gt_coverage(r.sequence, int(r.frame))
        ignore[(r.sequence, int(r.frame))] = c.pop("ignore")
        c["split"] = r.split
        cov_rows.append(c)
    cov = pd.DataFrame(cov_rows)
    inv = inv.merge(cov[["sequence", "frame", "coverage", "tra_uncovered"]].rename(
        columns={"coverage": "gt_coverage", "tra_uncovered": "gt_unannotated_nuclei"}),
        on=["sequence", "frame"], how="left")
    # tam kare GT metriği: kapsam belirlenebildi ve anotasyonsuz çekirdekler yok sayıldı
    inv["gt_eval"] = np.where(inv.has_gt_seg == 1, np.where(inv.gt_coverage >= 1.0, "full",
                                                             "partial_masked"), "none")
    cols = ["sequence", "frame", "split", "label", "buffer", "has_st", "has_gt_seg", "gt_eval",
            "gt_coverage", "gt_unannotated_nuclei", "has_tra", "n_tra", "dtype", "height", "width",
            "int_min", "int_max", "int_mean", "int_p99_9", "vize_role"]
    inv = inv[cols]
    inv.to_csv(C.OUT_DIR / "split.csv", index=False)
    cov.to_csv(C.OUT_DIR / "gt_coverage.csv", index=False)
    np.savez_compressed(C.WORK_DIR / "gt_ignore.npz",
                        **{f"{s}_{t:03d}": m for (s, t), m in ignore.items()})

    counts = D.split_counts(inv)
    counts.to_csv(C.OUT_DIR / "split_counts.csv", index=False)
    tracks = D.track_overlap(inv)
    tracks.to_csv(C.OUT_DIR / "track_overlap.csv", index=False)
    vize = D.vize_overlap(inv)
    vize.to_csv(C.OUT_DIR / "vize_overlap.csv", index=False)

    # Ortak yoğunluk aralığı: iki sekansın geliştirme karelerindeki ortak min/maks
    dev = inv[inv.split == "dev"]
    lo, hi = int(dev.int_min.min()), int(dev.int_max.max())

    if verbose:
        print(counts.to_string(index=False))
        print("\nGT kapsamı:\n", cov.drop(columns=[]).to_string(index=False))
        print("\nİz kesişimleri:\n", tracks.to_string(index=False))
        print("\nVize örtüşmesi:\n", vize.to_string(index=False))
        print(f"\nOrtak yoğunluk aralığı (dev): [{lo}, {hi}]")
    return {"inv": inv, "cov": cov, "tracks": tracks, "vize": vize, "lo": lo, "hi": hi}
