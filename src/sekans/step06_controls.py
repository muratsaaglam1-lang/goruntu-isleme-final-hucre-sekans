"""Adım 06: üç kontrol incelemesi, hata galerisi ve bonus deneyleri (B1-B4).

Bütün kontroller sabit maskeler ve kaydedilmiş tahminler üzerinde çalışır; ayar değiştirmez.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import classify as CL
from . import config as C
from . import data as D
from . import features as F
from . import segeval as E
from . import step03_segment as S3
from . import step04_features as S4
from . import step05_classify as S5

BOUNDARY_FEATS = ["area", "perimeter", "circularity", "mean", "contrast", "entropy"]


def gt_edge_removed(seq: str, t: int) -> np.ndarray:
    gt = D.read_gt(seq, t).astype(np.int32)
    edge = set(np.unique(np.concatenate([gt[0], gt[-1], gt[:, 0], gt[:, -1]])))
    return np.where(np.isin(gt, list(edge - {0})), 0, gt)


# ---------------------------------------------------------------------------
# Kontrol 1: görsel tahmin ile D12
# ---------------------------------------------------------------------------
def visual_vs_d12(preds: pd.DataFrame) -> pd.DataFrame:
    vg = pd.read_csv(C.OUT_DIR / "visual_guess.csv", dtype={"sequence": str, "guess": str})
    out = vg.copy()
    for m in ("A", "B"):
        d12 = preds[(preds.method == m) & (preds.experiment == "D12")][["sequence", "frame", "pred"]]
        out = out.merge(d12.rename(columns={"pred": f"D12_{m}"}), on=["sequence", "frame"], how="left")
        out[f"D12_{m}_correct"] = (out[f"D12_{m}"] == out.label).astype(int)
    out.to_csv(C.OUT_DIR / "control_visual.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Kontrol 3: sınır hatasının etkisi (GT ile bire bir eşleştirme)
# ---------------------------------------------------------------------------
def gt_matches() -> pd.DataFrame:
    sp = D.load_split()
    gtf = sp[(sp.has_gt_seg == 1) & (sp.split != "buffer")]
    labs = {m: S3.load_labels(m) for m in S3.METHODS}
    rows = []
    for r in gtf.itertuples():
        gt = gt_edge_removed(r.sequence, r.frame)
        ids = [int(i) for i in np.unique(gt) if i > 0]
        match = {m: {g: (p, iou) for p, g, iou in E.match_iou(labs[m][S3._k(r.sequence, r.frame)], gt)}
                 for m in S3.METHODS}
        for g in ids:
            row = dict(sequence=r.sequence, frame=r.frame, split=r.split, label=r.label, gt_id=g)
            for m in S3.METHODS:
                p = match[m].get(g)
                row[f"obj_{m}"] = p[0] if p else np.nan
                row[f"iou_{m}"] = p[1] if p else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def boundary_effect(cells: pd.DataFrame, gt_cells: pd.DataFrame, mt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    both = mt.dropna(subset=["obj_A", "obj_B"]).copy()
    g = gt_cells.set_index(["sequence", "frame", "obj_id"])
    c = cells.set_index(["method", "sequence", "frame", "obj_id"])
    rows = []
    for r in both.itertuples():
        row = dict(sequence=r.sequence, frame=r.frame, split=r.split, gt_id=r.gt_id,
                   iou_A=r.iou_A, iou_B=r.iou_B)
        ref = g.loc[(r.sequence, r.frame, r.gt_id)]
        for m in S3.METHODS:
            obj = int(getattr(r, f"obj_{m}"))
            val = c.loc[(m, r.sequence, r.frame, obj)]
            for f in BOUNDARY_FEATS:
                row[f"absdiff_{m}_{f}"] = abs(float(val[f]) - float(ref[f]))
                row[f"reldiff_{m}_{f}"] = abs(float(val[f]) - float(ref[f])) / abs(float(ref[f])) if float(ref[f]) else np.nan
        rows.append(row)
    det = pd.DataFrame(rows)
    summ = []
    for m in S3.METHODS:
        for f in BOUNDARY_FEATS:
            s = det[f"absdiff_{m}_{f}"]
            summ.append(dict(method=m, feature=f, n=int(s.notna().sum()), mean_absdiff=s.mean(),
                             median_absdiff=s.median(), mean_reldiff=det[f"reldiff_{m}_{f}"].mean()))
    summ = pd.DataFrame(summ)
    counts = dict(gt_nuclei=len(mt), matched_A=int(mt.obj_A.notna().sum()),
                  matched_B=int(mt.obj_B.notna().sum()), matched_both=len(both),
                  unmatched_A=int(mt.obj_A.isna().sum()), unmatched_B=int(mt.obj_B.isna().sum()))
    summ.attrs["counts"] = counts
    return det, summ


# ---------------------------------------------------------------------------
# Hata galerisi: tür başına sayılar ve örnekler
# ---------------------------------------------------------------------------
def error_catalog(preds: pd.DataFrame) -> pd.DataFrame:
    fr = S3.frames()
    rows = []
    for m in S3.METHODS:
        labs = S3.load_labels(m)
        for r in fr.itertuples():
            lab = labs[S3._k(r.sequence, r.frame)]
            oe = E.object_errors(lab, D.read_tra(r.sequence, r.frame), D.read_st(r.sequence, r.frame))
            for kind, ids in (("fazladan", oe["fp_ids"]), ("birleşmiş", oe["merged_ids"])):
                for i in ids:
                    rows.append(dict(method=m, sequence=r.sequence, frame=r.frame, split=r.split, kind=kind, obj_id=i))
            for t in oe["missed_ids"]:
                rows.append(dict(method=m, sequence=r.sequence, frame=r.frame, split=r.split, kind="kaçırılmış", track_id=t))
            if oe["split_cells"]:
                rows.append(dict(method=m, sequence=r.sequence, frame=r.frame, split=r.split, kind="parçalanmış",
                                 count=oe["split_cells"]))
    cat = pd.DataFrame(rows)
    # yanlış sınıflandırılan test örnekleri (D07 çekirdek, D16 kare)
    for exp in ("D07", "D15", "D16"):
        w = preds[(preds.experiment == exp) & (preds.split == "test") & (preds.pred != preds.y_true)]
        for r in w.itertuples():
            rows.append(dict(method=r.method, sequence=r.sequence, frame=r.frame, split="test",
                             kind=f"yanlış sınıf ({exp})", obj_id=getattr(r, "obj_id", np.nan)))
    cat = pd.DataFrame(rows)
    cat.to_csv(C.OUT_DIR / "error_catalog.csv", index=False)
    return cat


# ---------------------------------------------------------------------------
# Bonus B1: referans maskelerle sınıflandırma (D07)
# ---------------------------------------------------------------------------
def bonus_b1(cells: pd.DataFrame, gt_cells: pd.DataFrame) -> pd.DataFrame:
    sp = D.load_split()
    ign = np.load(C.WORK_DIR / "gt_ignore.npz")
    gtf = sp[(sp.has_gt_seg == 1) & (sp.split != "buffer")]
    keep = set((r.sequence, int(r.frame)) for r in gtf.itertuples())
    rows = []
    for m in S3.METHODS:
        labs = S3.load_labels(m)
        cm = cells[(cells.method == m)]
        cm = cm[[(s, int(f)) in keep for s, f in zip(cm.sequence, cm.frame)]].copy()
        ok = []
        for r in cm.itertuples():
            k = S3._k(r.sequence, r.frame)
            lab = labs[k]
            ig = ign[k] if k in ign.files else np.zeros(lab.shape, bool)
            px = lab == r.obj_id
            ok.append(ig[px].mean() < 0.5)  # yalnızca kapsamı doğrulanmış bölgedeki nesneler
        cm = cm[np.array(ok, bool)]
        rows.append(cm)
    data = pd.concat(rows + [gt_cells.assign(method="GT")], ignore_index=True)
    out = []
    for m in ("A", "B", "GT"):
        d = data[data.method == m].reset_index(drop=True)
        n = {(s, k): int(((d.split == s) & (d.label == k)).sum()) for s in S5.SPLITS for k in (0, 1)}
        nf = {(s, k): d[(d.split == s) & (d.label == k)].drop_duplicates(["sequence", "frame"]).shape[0]
              for s in S5.SPLITS for k in (0, 1)}
        if min(n[("dev", 0)], n[("dev", 1)]) < 2:
            continue
        nm = S5.NucleusModel(d, C.FEATURES)
        p = nm.nearest(C.FEATURES)
        for s in ("val", "test"):
            g = p[p.split == s]
            met = CL.metrics(g.y_true, g.pred) if len(g) else {}
            out.append(dict(mask=m, split=s, dev_nuclei_0=n[("dev", 0)], dev_nuclei_1=n[("dev", 1)],
                            frames_0=nf[(s, 0)], frames_1=nf[(s, 1)], nuclei_0=n[(s, 0)], nuclei_1=n[(s, 1)],
                            **{k: met.get(k, np.nan) for k in ("accuracy", "balanced_accuracy", "f1")}))
    res = pd.DataFrame(out)
    res.to_csv(C.OUT_DIR / "bonus_b1.csv", index=False)
    return res


# ---------------------------------------------------------------------------
# Bonus B2: aynı GT çekirdeklerinde A-D07 ve B-D07
# ---------------------------------------------------------------------------
def bonus_b2(preds: pd.DataFrame, mt: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    both = mt[(mt.split == "test")].dropna(subset=["obj_A", "obj_B"])
    d07 = preds[(preds.experiment == "D07") & (preds.split == "test")]
    pa = d07[d07.method == "A"].set_index(["sequence", "frame", "obj_id"])
    pb = d07[d07.method == "B"].set_index(["sequence", "frame", "obj_id"])
    rows = []
    for r in both.itertuples():
        a = pa.loc[(r.sequence, r.frame, int(r.obj_A))]
        b = pb.loc[(r.sequence, r.frame, int(r.obj_B))]
        rows.append(dict(sequence=r.sequence, frame=r.frame, gt_id=r.gt_id, y_true=r.label,
                         pred_A=int(a.pred), pred_B=int(b.pred)))
    common = pd.DataFrame(rows)
    out = []
    for m in ("A", "B"):
        alls = d07[d07.method == m]
        out.append(dict(method=m, subset="tüm test nesneleri", **CL.metrics(alls.y_true, alls.pred)))
        if len(common):
            out.append(dict(method=m, subset="ortak GT çekirdekleri", **CL.metrics(common.y_true, common[f"pred_{m}"])))
    res = pd.DataFrame(out)
    ca = common.pred_A == common.y_true if len(common) else pd.Series(dtype=bool)
    cb = common.pred_B == common.y_true if len(common) else pd.Series(dtype=bool)
    table = {"ikisi de doğru": int((ca & cb).sum()), "yalnız A doğru": int((ca & ~cb).sum()),
             "yalnız B doğru": int((~ca & cb).sum()), "ikisi de yanlış": int((~ca & ~cb).sum()),
             "ortak çekirdek": len(common)}
    res.to_csv(C.OUT_DIR / "bonus_b2.csv", index=False)
    pd.DataFrame([table]).to_csv(C.OUT_DIR / "bonus_b2_agreement.csv", index=False)
    return res, table


# ---------------------------------------------------------------------------
# Bonus B3: arka planın ayırt ediciliği
# ---------------------------------------------------------------------------
def bonus_b3(cells: pd.DataFrame, d13: pd.DataFrame) -> pd.DataFrame:
    fr = S5.frame_list()
    lo, hi = S4.common_range()
    labs = {m: S3.load_labels(m) for m in S3.METHODS}
    disk = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
    rows = []
    for r in fr.itertuples():
        k = S3._k(r.sequence, r.frame)
        img = D.read_raw(r.sequence, r.frame)
        union = (labs["A"][k] > 0) | (labs["B"][k] > 0)
        bg = ~ndi.binary_dilation(union, structure=disk)
        fo = F.first_order(img[bg].astype(float), lo, hi)
        row = dict(sequence=r.sequence, frame=r.frame, split=r.split, label=r.label,
                   frame_mean=float(img.mean()), **{f"bg_{k2}": v for k2, v in fo.items()})
        for m in S3.METHODS:
            c = cells[(cells.method == m) & (cells.sequence == r.sequence) & (cells.frame == r.frame)]
            row[f"nuc_mean_{m}"] = float(c["mean"].mean()) if len(c) else np.nan
        rows.append(row)
    bgdf = pd.DataFrame(rows)
    bgdf.to_csv(C.OUT_DIR / "bonus_b3_frames.csv", index=False)

    from . import analysis as AN
    inputs = {"Kare ortalaması": ["frame_mean"],
              "Arka plan 8 yoğunluk": [f"bg_{k2}" for k2 in C.FIRST_ORDER],
              "Çekirdek ortalamalarının ortalaması (A)": ["nuc_mean_A"],
              "Çekirdek ortalamalarının ortalaması (B)": ["nuc_mean_B"]}
    out = []
    for name, cols in inputs.items():
        has = bgdf[cols].notna().all(axis=1)
        d = bgdf[has].reset_index(drop=True)
        dev = d.split == "dev"
        X, _ = AN.clean(d, cols, dev)
        Z = AN.Scaler(X[dev])(X)
        cent = CL.centroids(Z[dev], d.label[dev])
        p = CL.nearest_centroid(cent, Z)
        full = bgdf[["split", "label"]].copy()
        full["pred"] = CL.NO_DECISION
        full.loc[bgdf.index[has], "pred"] = p.pred.values
        for s in ("val", "test"):
            g = full[full.split == s]
            out.append(dict(input=name, dim=len(X.columns), split=s, **CL.metrics(g.label, g.pred)))
    for m in S3.METHODS:
        g13 = d13[d13.method == m]
        for s in ("val", "test"):
            g = g13[g13.split == s]
            out.append(dict(input=f"D13 ({m})", dim=72, split=s, **CL.metrics(g.y_true, g.pred)))
    res = pd.DataFrame(out)
    res.to_csv(C.OUT_DIR / "bonus_b3.csv", index=False)
    return res


# ---------------------------------------------------------------------------
# Bonus B4: tekrarlayan çekirdek izleri
# ---------------------------------------------------------------------------
def bonus_b4(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fr = S3.frames()
    rows, match_rows = [], []
    for m in S3.METHODS:
        labs = S3.load_labels(m)
        for r in fr.itertuples():
            lab = labs[S3._k(r.sequence, r.frame)]
            tra = D.read_tra(r.sequence, r.frame)
            mm = E.match_markers(lab, tra)
            n_t = len([i for i in np.unique(tra) if i > 0])
            rows.append(dict(method=m, sequence=r.sequence, frame=r.frame, split=r.split,
                             markers=n_t, objects=int(lab.max()), matched=len(mm),
                             unmatched_markers=n_t - len(mm), unmatched_objects=int(lab.max()) - len(mm)))
            for tid, oid in mm.items():
                match_rows.append(dict(method=m, sequence=r.sequence, frame=r.frame, split=r.split,
                                       track_id=tid, obj_id=oid))
    mstat = pd.DataFrame(rows)
    mt = pd.DataFrame(match_rows)
    out = []
    for m in S3.METHODS:
        x = mt[mt.method == m]
        shared = {}
        for seq in C.SEQUENCES:
            te = set(x[(x.sequence == seq) & (x.split == "test")].track_id)
            dv = set(x[(x.sequence == seq) & (x.split == "dev")].track_id)
            shared[seq] = dv
            out.append(dict(method=m, sequence=seq, kind="iz örtüşmesi", test_tracks=len(te),
                            shared_with_dev=len(te & dv),
                            pct=100 * len(te & dv) / len(te) if te else np.nan))
        d07 = preds[(preds.method == m) & (preds.experiment == "D07") & (preds.split == "test")]
        t = x[x.split == "test"].merge(d07, on=["sequence", "frame", "obj_id"], how="inner")
        t["shared"] = [tid in shared[s] for s, tid in zip(t.sequence, t.track_id)]
        for name, g in (("eşleşen tüm test nesneleri", t), ("ortak izler çıkarıldıktan sonra", t[~t.shared])):
            met = CL.metrics(g.y_true, g.pred)
            out.append(dict(method=m, kind=name, objects=len(g), **met))
    res = pd.DataFrame(out)
    res.to_csv(C.OUT_DIR / "bonus_b4.csv", index=False)
    mstat.to_csv(C.OUT_DIR / "bonus_b4_matching.csv", index=False)
    return res, mstat
