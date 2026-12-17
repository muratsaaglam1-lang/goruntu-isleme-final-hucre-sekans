"""Veri erişimi, envanter, ortak bölünme (split.csv), anotasyon kapsamı ve iz kesişimleri."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import config as C


# ---------------------------------------------------------------------------
# Dosya yolları ve okuma
# ---------------------------------------------------------------------------
def raw_path(seq: str, t: int) -> Path:
    return C.DATA_DIR / seq / f"t{t:03d}.tif"


def st_path(seq: str, t: int) -> Path:
    return C.DATA_DIR / f"{seq}_ST" / "SEG" / f"man_seg{t:03d}.tif"


def gt_path(seq: str, t: int) -> Path:
    return C.DATA_DIR / f"{seq}_GT" / "SEG" / f"man_seg{t:03d}.tif"


def tra_path(seq: str, t: int) -> Path:
    return C.DATA_DIR / f"{seq}_GT" / "TRA" / f"man_track{t:03d}.tif"


@lru_cache(maxsize=400)
def read_raw(seq: str, t: int) -> np.ndarray:
    return tifffile.imread(raw_path(seq, t))


@lru_cache(maxsize=200)
def read_st(seq: str, t: int) -> np.ndarray:
    return tifffile.imread(st_path(seq, t))


@lru_cache(maxsize=100)
def read_gt(seq: str, t: int) -> np.ndarray | None:
    p = gt_path(seq, t)
    return tifffile.imread(p) if p.exists() else None


@lru_cache(maxsize=400)
def read_tra(seq: str, t: int) -> np.ndarray:
    return tifffile.imread(tra_path(seq, t))


def tra_ids(seq: str, t: int) -> set[int]:
    ids = np.unique(read_tra(seq, t))
    return set(int(i) for i in ids if i > 0)


def read_lineage(seq: str) -> pd.DataFrame:
    """man_track.txt: L B E P (iz kimliği, başlangıç, bitiş, ebeveyn)."""
    p = C.DATA_DIR / f"{seq}_GT" / "TRA" / "man_track.txt"
    return pd.read_csv(p, sep=r"\s+", header=None, names=["track", "begin", "end", "parent"])


# ---------------------------------------------------------------------------
# Envanter ve split.csv
# ---------------------------------------------------------------------------
def vize_roles() -> dict[tuple[str, int], str]:
    """Vizede kullanılan karelerin rolleri (selected_frames.csv)."""
    p = C.VIZE_DIR / "selected_frames.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype={"sequence": str})
    return {(r.sequence, int(r.frame)): r.group for r in df.itertuples()}


def build_inventory() -> pd.DataFrame:
    roles = vize_roles()
    rows = []
    for seq in C.SEQUENCES:
        files = sorted((C.DATA_DIR / seq).glob("t*.tif"))
        assert len(files) == C.N_FRAMES, (seq, len(files))
        # sayısal zaman indeksine göre sırala ve eşleştir
        frames = sorted(int(f.stem[1:]) for f in files)
        assert frames == list(range(C.N_FRAMES))
        for t in frames:
            x = read_raw(seq, t)
            ids = tra_ids(seq, t)
            rows.append(dict(
                sequence=seq, frame=t, split=C.split_of(t), label=C.CLASS_OF[seq],
                buffer=int(C.split_of(t) == "buffer"),
                dtype=str(x.dtype), height=x.shape[0], width=x.shape[1],
                int_min=int(x.min()), int_max=int(x.max()), int_mean=round(float(x.mean()), 4),
                int_p99_9=float(np.percentile(x, 99.9)),
                has_st=int(st_path(seq, t).exists()), has_gt_seg=int(gt_path(seq, t).exists()),
                has_tra=int(tra_path(seq, t).exists()), n_tra=len(ids),
                vize_role=roles.get((seq, t), ""),
            ))
    return pd.DataFrame(rows)


def split_counts(inv: pd.DataFrame) -> pd.DataFrame:
    g = inv.groupby(["sequence", "split"]).agg(
        frames=("frame", "size"), gt_seg=("has_gt_seg", "sum"), st=("has_st", "sum"),
        tra=("has_tra", "sum"), tra_markers=("n_tra", "sum"))
    return g.reset_index()


# ---------------------------------------------------------------------------
# GT anotasyon kapsamı
# ---------------------------------------------------------------------------
def gt_coverage(seq: str, t: int, ignore_radius: int = 25, margin: int = 5) -> dict | None:
    """GT/SEG karesinde her TRA işaretinin bir GT nesnesiyle örtüşüp örtüşmediğini denetler.

    Örtüşmeyen (anotasyonsuz) çekirdekler için yok sayılacak bölge üretilir:
    işaretle örtüşen ST nesnesi veya ST yoksa işaretin ``ignore_radius`` ile genişletilmiş hali.
    Bölge, sınır farklarının yanlış pozitif sayılmaması için ``margin`` piksel genişletilir.
    Dönüş: özet sözlüğü ve ``ignore`` maskesi.
    """
    from scipy import ndimage as ndi
    gt = read_gt(seq, t)
    if gt is None:
        return None
    tra = read_tra(seq, t)
    st = read_st(seq, t)
    ignore = np.zeros(gt.shape, bool)
    covered, uncovered = [], []
    for i in sorted(tra_ids(seq, t)):
        m = tra == i
        hit = gt[m]
        if np.count_nonzero(hit) / m.sum() >= 0.5:
            covered.append(i)
            continue
        uncovered.append(i)
        st_ids = np.unique(st[m])
        st_ids = st_ids[st_ids > 0]
        if len(st_ids):
            ignore |= np.isin(st, st_ids)
        else:
            ignore |= ndi.binary_dilation(m, iterations=ignore_radius)
    if margin and ignore.any():
        ignore = ndi.binary_dilation(ignore, iterations=margin)
    ignore &= gt == 0  # GT'de etiketli pikseller asla yok sayılmaz
    gt_ids = set(int(v) for v in np.unique(gt) if v > 0)
    gt_without_marker = [g for g in gt_ids if not np.any(tra[gt == g])]
    return dict(sequence=seq, frame=t, n_gt_objects=len(gt_ids), n_tra=len(covered) + len(uncovered),
                tra_covered=len(covered), tra_uncovered=len(uncovered),
                coverage=round(len(covered) / max(1, len(covered) + len(uncovered)), 4),
                gt_without_marker=len(gt_without_marker),
                ignore_pixels=int(ignore.sum()), ignore=ignore)


# ---------------------------------------------------------------------------
# Bağımsızlık kontrolü: TRA iz kimliklerinin bloklar arası kesişimi
# ---------------------------------------------------------------------------
def track_overlap(inv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seq in C.SEQUENCES:
        sets = {}
        for sp in ("dev", "val", "test", "buffer"):
            ids: set[int] = set()
            for t in inv.query("sequence == @seq and split == @sp").frame:
                ids |= tra_ids(seq, int(t))
            sets[sp] = ids
        for a, b in (("test", "dev"), ("test", "val"), ("val", "dev")):
            inter = sets[a] & sets[b]
            rows.append(dict(sequence=seq, block_a=a, block_b=b, tracks_a=len(sets[a]),
                             tracks_b=len(sets[b]), shared=len(inter),
                             shared_pct_of_a=round(100 * len(inter) / max(1, len(sets[a])), 1)))
        allthree = sets["test"] & sets["val"] & sets["dev"]
        rows.append(dict(sequence=seq, block_a="test", block_b="val&dev", tracks_a=len(sets["test"]),
                         tracks_b=len(sets["val"] & sets["dev"]), shared=len(allthree),
                         shared_pct_of_a=round(100 * len(allthree) / max(1, len(sets["test"])), 1)))
    return pd.DataFrame(rows)


def vize_overlap(inv: pd.DataFrame) -> pd.DataFrame:
    v = inv[inv.vize_role != ""]
    return (v.groupby(["vize_role", "sequence", "split"]).frame
            .apply(lambda s: " ".join(str(int(x)) for x in sorted(s))).reset_index()
            .rename(columns={"frame": "frames"}))


def keys(inv: pd.DataFrame, split: str | None = None) -> list[tuple[str, int]]:
    df = inv if split is None else inv[inv.split == split]
    return [(r.sequence, int(r.frame)) for r in df.itertuples()]


def load_split() -> pd.DataFrame:
    return pd.read_csv(C.OUT_DIR / "split.csv", dtype={"sequence": str})
