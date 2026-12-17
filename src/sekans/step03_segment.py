"""Adım 03: iki yöntemin maskeleri, ortak son işlem, nesne kaydı ve segmentasyon ölçütleri.

Son işlem ayarı (watershed, doluluk sınırı) yalnızca geliştirme karelerinde, iki yöntemin sayım
MAE ortalamasına göre bir kez seçilir ve A ile B'ye aynen uygulanır. Eşitlikte daha basit ayar.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import method_a as A
from . import postprocess as PP
from . import segeval as E
from . import step02_method_a as S2
from . import unet_infer as U

METHODS = ("A", "B")
PP_GRID = [
    {"name": "P0: CCL", "watershed": False, "min_solidity": None},
    {"name": "P1: CCL + doluluk>=0.80", "watershed": False, "min_solidity": 0.80},
    {"name": "P2: watershed", "watershed": True, "min_solidity": None},
    {"name": "P3: watershed + doluluk>=0.80", "watershed": True, "min_solidity": 0.80},
]
# İkinci tur (yalnız dev): kayıp çekirdek tanısı sonrası kenar kuralı ve alan eşiği.
# Kenar nesneleri sayımda tutulur ancak öznitelik tablosuna alınmaz (şekil bozuk).
PP_GRID2 = [
    {"name": f"P2{b}-{a}", "watershed": True, "min_solidity": None, "clear_border": cb, "min_area": a}
    for cb, b in ((True, "k-"), (False, "k+")) for a in (150, 200, 300)
]


def frames() -> pd.DataFrame:
    sp = D.load_split()
    return sp[sp.split != "buffer"].reset_index(drop=True)


def _k(seq, t):
    return f"{seq}_{int(t):03d}"


# ---------------------------------------------------------------------------
# 1) Son işlem öncesi maskeler ve süreler
# ---------------------------------------------------------------------------
def produce_masks(cpu_timing: bool = True) -> pd.DataFrame:
    fr = frames()
    cfg_a = S2.load_chosen()
    pa = {}
    pb = {}
    rows = []
    gpu = U.Predictor()
    cpu = U.Predictor("cpu") if cpu_timing else None
    # ısınma (ilk CUDA çağrısının kurulum süresi ölçüme girmesin)
    gpu.timed(D.read_raw("01", 43))
    for r in fr.itertuples():
        img = D.read_raw(r.sequence, r.frame)
        ma, ta, info = A.run(img, cfg_a)
        mb_png = U.read_png(r.sequence, r.frame)
        mb, tb = gpu.timed(img)
        same = bool(np.array_equal(mb, mb_png))
        tbc = cpu.timed(img)[1] if cpu is not None else np.nan
        pa[_k(r.sequence, r.frame)] = ma
        pb[_k(r.sequence, r.frame)] = mb_png
        rows.append(dict(sequence=r.sequence, frame=r.frame, split=r.split, A_seg_ms=1000 * ta,
                         A_C=info["C"], A_sigma_hat=info.get("sigma_hat", np.nan), B_gpu_ms=1000 * tb,
                         B_cpu_ms=1000 * tbc, B_png_match=same, B_pixel_diff=int((mb != mb_png).sum())))
    np.savez_compressed(C.WORK_DIR / "pre_A.npz", **pa)
    np.savez_compressed(C.WORK_DIR / "pre_B.npz", **pb)
    t = pd.DataFrame(rows)
    t.to_csv(C.WORK_DIR / "mask_timing.csv", index=False)
    return t


def retime(repeats: int = 3) -> pd.DataFrame:
    """A ve B (GPU) sürelerini kare başına ``repeats`` ölçümün medyanıyla günceller (vizedeki gibi)."""
    fr = frames()
    cfg_a = S2.load_chosen()
    gpu = U.Predictor()
    for _ in range(3):
        gpu.timed(D.read_raw("01", 43))
    t = pd.read_csv(C.WORK_DIR / "mask_timing.csv", dtype={"sequence": str})
    a_ms, b_ms = [], []
    for r in fr.itertuples():
        img = D.read_raw(r.sequence, r.frame)
        a_ms.append(1000 * np.median([A.run(img, cfg_a)[1] for _ in range(repeats)]))
        b_ms.append(1000 * np.median([gpu.timed(img)[1] for _ in range(repeats)]))
    t["A_seg_ms"], t["B_gpu_ms"] = a_ms, b_ms
    t["timing_repeats"] = repeats
    t.to_csv(C.WORK_DIR / "mask_timing.csv", index=False)
    return t


def load_pre(method: str) -> dict[str, np.ndarray]:
    z = np.load(C.WORK_DIR / f"pre_{method}.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# 2) Son işlem ayarının geliştirmede seçimi
# ---------------------------------------------------------------------------
def choose_postprocess(grid: list[dict] | None = None, tag: str = "") -> tuple[dict, pd.DataFrame]:
    grid = grid or PP_GRID
    fr = frames()
    dev = fr[fr.split == "dev"]
    pre = {m: load_pre(m) for m in METHODS}
    rows = []
    for g in grid:
        for m in METHODS:
            for r in dev.itertuples():
                lab, _ = PP.objects(pre[m][_k(r.sequence, r.frame)], g)
                rows.append(dict(setting=g["name"], method=m, sequence=r.sequence, frame=r.frame,
                                 err=int(lab.max()) - int(r.n_tra)))
    df = pd.DataFrame(rows)
    summ = []
    for (s, m), g in df.groupby(["setting", "method"]):
        summ.append(dict(setting=s, method=m, **E.count_summary(g.err)))
    summ = pd.DataFrame(summ)
    score = summ.groupby("setting").MAE.mean()
    order = [g["name"] for g in grid]
    best = min(order, key=lambda n: (round(score[n], 6), order.index(n)))
    chosen = next(g for g in grid if g["name"] == best)
    summ["selected"] = (summ.setting == best).astype(int)
    summ.to_csv(C.OUT_DIR / f"postprocess_selection{tag}.csv", index=False)
    with open(C.WORK_DIR / "postprocess_chosen.json", "w", encoding="utf-8") as f:
        json.dump({**PP.DEFAULT, **chosen}, f, ensure_ascii=False, indent=2)
    return chosen, summ


def load_pp() -> dict:
    with open(C.WORK_DIR / "postprocess_chosen.json", encoding="utf-8") as f:
        p = json.load(f)
    p.pop("name", None)
    return p


# ---------------------------------------------------------------------------
# 3) Nesne kaydı ve segmentasyon ölçütleri
# ---------------------------------------------------------------------------
def _gt_object_dice(lab: np.ndarray, gt: np.ndarray) -> float:
    ids = [int(i) for i in np.unique(gt) if i > 0]
    if not ids:
        return np.nan
    pa, gb, inter = E.contingency(lab, gt)
    ap, ag = np.bincount(lab.ravel()), np.bincount(gt.ravel())
    best = {}
    for i, j, n in zip(pa, gb, inter):
        d = 2 * n / (ap[i] + ag[j])
        best[int(j)] = max(best.get(int(j), 0.0), d)
    return float(np.mean([best.get(j, 0.0) for j in ids]))


def segment_all() -> pd.DataFrame:
    fr = frames()
    pp = load_pp()
    timing = pd.read_csv(C.WORK_DIR / "mask_timing.csv", dtype={"sequence": str})
    timing = timing.set_index(["sequence", "frame"])
    ign = np.load(C.WORK_DIR / "gt_ignore.npz")
    rows = []
    for m in METHODS:
        pre = load_pre(m)
        labels = {}
        for r in fr.itertuples():
            key = _k(r.sequence, r.frame)
            mp = pre[key]
            lab, info = PP.objects(mp, pp)
            labels[key] = lab
            st = D.read_st(r.sequence, r.frame)
            tra = D.read_tra(r.sequence, r.frame)
            row = dict(method=m, sequence=r.sequence, frame=r.frame, split=r.split,
                       n_pred=int(lab.max()), n_ref=int(r.n_tra),
                       count_err=int(lab.max()) - int(r.n_tra))
            for stage, mk in (("pre", mp), ("post", lab)):
                pm = E.pixel_metrics(mk, st)
                row.update({f"st_{stage}_{k}": v for k, v in pm.items() if k in ("dice", "iou", "precision", "recall")})
            gt = D.read_gt(r.sequence, r.frame)
            if gt is not None:
                ig = ign[key] if key in ign.files else None
                pm = E.pixel_metrics(lab, gt, ig)
                row.update({f"gt_{k}": v for k, v in pm.items() if k in ("dice", "iou", "precision", "recall")})
                row["gt_eval"] = r.gt_eval
                row["gt_obj_dice"] = _gt_object_dice(lab, gt)
            oe = E.object_errors(lab, tra, st)
            row.update({k: v for k, v in oe.items() if not k.endswith("_ids")})
            row.update({f"marker_{k}": v for k, v in PP.marker_survival(mp, lab, tra).items()})
            row["removed_small"] = info["removed_small"]
            row["removed_border"] = info["removed_border"]
            row["removed_shape"] = info["removed_shape"]
            tm = timing.loc[(r.sequence, r.frame)]
            seg_ms = tm.A_seg_ms if m == "A" else tm.B_gpu_ms
            row["seg_ms"] = seg_ms
            row["post_ms"] = 1000 * info["time_s"]
            row["total_ms"] = seg_ms + 1000 * info["time_s"]
            if m == "B":
                row["total_ms_cpu"] = tm.B_cpu_ms + 1000 * info["time_s"]
            rows.append(row)
        np.savez_compressed(C.WORK_DIR / f"labels_{m}.npz", **labels)
    seg = pd.DataFrame(rows)
    seg.to_csv(C.OUT_DIR / "segmentation.csv", index=False)
    return seg


def refresh_object_errors() -> pd.DataFrame:
    """Nesne hata sütunlarını kayıtlı etiketlerden yeniden hesaplar (maske, süre ve tahminler değişmez)."""
    seg = pd.read_csv(C.OUT_DIR / "segmentation.csv", dtype={"sequence": str})
    for m in METHODS:
        labs = load_labels(m)
        for i in seg.index[seg.method == m]:
            s, t = seg.at[i, "sequence"], int(seg.at[i, "frame"])
            oe = E.object_errors(labs[_k(s, t)], D.read_tra(s, t), D.read_st(s, t))
            for k, v in oe.items():
                if not k.endswith("_ids"):
                    seg.at[i, k] = v
    seg.to_csv(C.OUT_DIR / "segmentation.csv", index=False)
    return seg


def loss_causes(split: str = "dev") -> pd.DataFrame:
    """Gerçek çekirdek kaybı tanısı: her TRA işaretinin son işlemde neden düştüğü (yalnız dev)."""
    from scipy import ndimage as ndi
    from skimage import measure
    fr = frames()
    fr = fr[fr.split == split]
    pp = load_pp()
    p0 = {**pp, "clear_border": False, "min_area": 0}
    rows = []
    for m in METHODS:
        pre = load_pre(m)
        for r in fr.itertuples():
            mp = ndi.binary_fill_holes(pre[_k(r.sequence, r.frame)])
            lab0, _ = PP.objects(mp, p0)
            tra = D.read_tra(r.sequence, r.frame)
            H, W = tra.shape
            props = {p.label: p for p in measure.regionprops(lab0)}
            for t in [int(i) for i in np.unique(tra) if i > 0]:
                mk = tra == t
                ids, cnt = np.unique(lab0[mk], return_counts=True)
                ids, cnt = ids[ids > 0], cnt[ids > 0]
                if len(ids) == 0:
                    cause = "maskede yok"
                else:
                    p = props[int(ids[np.argmax(cnt)])]
                    r0, c0, r1, c1 = p.bbox
                    if pp["clear_border"] and (r0 == 0 or c0 == 0 or r1 == H or c1 == W):
                        cause = "kenar kuralı"
                    elif p.area < pp["min_area"]:
                        cause = "alan eşiği"
                    else:
                        cause = "korunur"
                rows.append(dict(method=m, sequence=r.sequence, cause=cause))
    df = pd.DataFrame(rows).groupby(["method", "sequence", "cause"]).size().unstack(fill_value=0).reset_index()
    df.to_csv(C.OUT_DIR / f"postprocess_loss_causes_{split}.csv", index=False)
    return df


def load_labels(method: str) -> dict[str, np.ndarray]:
    z = np.load(C.WORK_DIR / f"labels_{method}.npz")
    return {k: z[k] for k in z.files}


def summary(seg: pd.DataFrame) -> pd.DataFrame:
    """Yöntem x sekans x grup özetleri; piksel (ST, GT) ve sayım ölçütleri ayrı n ile."""
    out = []
    for keys, g in list(seg.groupby(["method", "sequence", "split"])) + \
            list(seg.groupby(["method", "sequence"])) + list(seg.groupby(["method"])):
        keys = keys if isinstance(keys, tuple) else (keys,)
        d = dict(method=keys[0], sequence=keys[1] if len(keys) > 1 else "01+02",
                 split=keys[2] if len(keys) > 2 else "tümü")
        cs = E.count_summary(g.count_err)
        d.update({"n_count": cs["n"], "MAE": cs["MAE"], "RMSE": cs["RMSE"], "bias": cs["bias"],
                  "exact": cs["exact"]})
        d["n_st"] = int(g.st_post_dice.notna().sum())
        for k in ("dice", "iou", "precision", "recall"):
            d[f"st_{k}"] = g[f"st_post_{k}"].mean()
            d[f"st_pre_{k}"] = g[f"st_pre_{k}"].mean()
        gg = g[g.gt_eval == "full"] if "gt_eval" in g else g.iloc[0:0]
        gm = g[g.gt_eval.isin(["full", "partial_masked"])] if "gt_eval" in g else g.iloc[0:0]
        d["n_gt_full"] = len(gg)
        d["gt_full_dice"] = gg.gt_dice.mean() if len(gg) else np.nan
        d["gt_full_iou"] = gg.gt_iou.mean() if len(gg) else np.nan
        d["n_gt_masked"] = len(gm)
        d["gt_masked_dice"] = gm.gt_dice.mean() if len(gm) else np.nan
        d["gt_masked_iou"] = gm.gt_iou.mean() if len(gm) else np.nan
        d["gt_obj_dice"] = gm.gt_obj_dice.mean() if len(gm) else np.nan
        d["missed"] = int(g.missed.sum())
        d["false_pos"] = int(g.false_pos.sum())
        d["merged_objs"] = int(g.merged_objs.sum())
        d["split_cells"] = int(g.split_cells.sum())
        d["markers_lost_postproc"] = int(g.marker_lost.sum())
        d["ms_per_frame"] = g.total_ms.mean()
        d["ms_per_frame_cpu"] = g.total_ms_cpu.mean() if "total_ms_cpu" in g and g.total_ms_cpu.notna().any() else np.nan
        out.append(d)
    s = pd.DataFrame(out)
    s.to_csv(C.OUT_DIR / "segmentation_summary.csv", index=False)
    return s
