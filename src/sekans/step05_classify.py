"""Adım 05: sınıf analizi, öznitelik seçimi ve D01-D16 (A ve B için ayrı, toplam 32 deney).

Merkezler, ölçek, doldurma değerleri ve seçimler yalnızca her yöntemin kendi geliştirme verisinden
hesaplanır. D12 kuralı doğrulamada kesinleştirilir. Test yalnızca tahmin üretiminde kullanılır.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import analysis as AN
from . import classify as CL
from . import config as C
from . import data as D
from . import step04_features as S4

GROUPS = {
    "D01": ("Birinci derece", C.FIRST_ORDER),
    "D02": ("Şekil", C.SHAPE),
    "D03": ("İkinci derece", C.TEXTURE),
    "D04": ("Birinci derece + şekil", C.FIRST_ORDER + C.SHAPE),
    "D05": ("Birinci + ikinci derece", C.FIRST_ORDER + C.TEXTURE),
    "D06": ("Şekil + ikinci derece", C.SHAPE + C.TEXTURE),
    "D07": ("Üç grubun tamamı", C.FEATURES),
}
SPLITS = ("dev", "val", "test")


def frame_list() -> pd.DataFrame:
    sp = D.load_split()
    return sp[sp.split != "buffer"][["sequence", "frame", "split", "label"]].reset_index(drop=True)


class NucleusModel:
    """Bir yöntemin çekirdek tablosu üzerinde temizleme, ölçek ve seçim."""

    def __init__(self, cells: pd.DataFrame, feats: list[str]):
        self.cells = cells.reset_index(drop=True)
        self.dev = self.cells.split == "dev"
        self.y = self.cells.label
        self.X, self.info = AN.clean(self.cells, feats, self.dev)
        self.scaler = AN.Scaler(self.X[self.dev])
        self.Z = self.scaler(self.X)

    def nearest(self, cols: list[str]) -> pd.DataFrame:
        cols = [c for c in cols if c in self.Z.columns]
        cent = CL.centroids(self.Z.loc[self.dev, cols], self.y[self.dev])
        out = CL.nearest_centroid(cent, self.Z[cols])
        return self._ids().join(out)

    def _ids(self) -> pd.DataFrame:
        return self.cells[["method", "sequence", "frame", "split", "label", "obj_id"]].rename(
            columns={"label": "y_true"})


def metric_rows(pred: pd.DataFrame, method: str, exp: str, unit: str, dim, feats, extra=None) -> list[dict]:
    rows = []
    for s in SPLITS:
        g = pred[pred.split == s]
        if len(g) == 0:
            continue
        m = CL.metrics(g.y_true, g.pred)
        rows.append(dict(method=method, experiment=exp, split=s, unit=unit, dim=dim,
                         features=" ".join(feats) if isinstance(feats, list) else feats,
                         **m, **(extra or {})))
    return rows


def run_method(method: str, cells_all: pd.DataFrame) -> dict:
    cells = cells_all[cells_all.method == method].reset_index(drop=True)
    frames = frame_list()
    preds, mets = [], []

    # --- Sınıf analizi ve seçim (24 öznitelik, çekirdek düzeyi) ------------------
    nm = NucleusModel(cells, C.FEATURES)
    raw24 = cells[C.FEATURES].replace([np.inf, -np.inf], np.nan)
    stats = AN.class_stats(nm.X[nm.dev], nm.y[nm.dev], raw24[nm.dev])
    sep = AN.separation(nm.X[nm.dev], nm.y[nm.dev])
    order = AN.select(nm.X[nm.dev], sep)
    sel = {k: AN.top_k(order, k) for k in C.SELECT_SIZES}

    def add(exp, unit, dim, feats, p, extra=None):
        p = p.assign(method=method, experiment=exp)
        preds.append(p)
        mets.extend(metric_rows(p, method, exp, unit, dim, feats, extra))

    for exp, (_, f) in GROUPS.items():
        fv = [c for c in f if c in nm.Z.columns]
        add(exp, "çekirdek", len(fv), fv, nm.nearest(fv))
    for exp, k in (("D08", 10), ("D09", 5), ("D10", 3)):
        add(exp, "çekirdek", len(sel[k][0]), sel[k][0], nm.nearest(sel[k][0]), {"readded": sel[k][1]})

    # D11: en yüksek Fisher puanlı tek özellik, orta nokta eşiği
    f1 = sep.feature.iloc[0]
    p11, thr = CL.threshold_rule(nm.X.loc[nm.dev, f1], nm.y[nm.dev], nm.X[f1])
    add("D11", "çekirdek", 1, [f1], nm._ids().join(p11), {"threshold": thr["threshold"],
                                                         "high_class": thr["high_class"]})

    # D12: D08-D10 için doğrulamada kare oyu dengeli doğruluğu
    cand = []
    for exp in ("D08", "D09", "D10"):
        p = next(x for x in preds if x.experiment.iloc[0] == exp)
        fv = CL.frame_votes(p, frames)
        bal = CL.metrics(fv[fv.split == "val"].y_true, fv[fv.split == "val"].pred)["balanced_accuracy"]
        dim = {"D08": 10, "D09": 5, "D10": 3}[exp]
        cand.append((exp, dim, bal, fv))
    best = sorted(cand, key=lambda c: (-c[2], c[1]))[0]
    d12 = best[3].assign(source=best[0])
    add("D12", "kare", best[1], f"{best[0]} oyları", d12,
        {"d12_source": best[0], "d12_val_bal_D08": cand[0][2], "d12_val_bal_D09": cand[1][2],
         "d12_val_bal_D10": cand[2][2]})

    # --- D13 ve D14: kare özetleri (72 sütun) ---------------------------------
    fs = AN.frame_summary(cells, C.FEATURES, ["sequence", "frame"])
    fs = frames.merge(fs, on=["sequence", "frame"], how="left")
    fs["n_nuclei"] = fs.n_nuclei.fillna(0).astype(int)
    has = fs.n_nuclei > 0
    fcols = [c for c in fs.columns if "__" in c]
    fdev = (fs.split == "dev") & has
    Xf, finfo = AN.clean(fs[has], fcols, fdev[has])
    fsc = AN.Scaler(Xf[fdev[has]])
    Zf = fsc(Xf)
    fsep = AN.separation(Xf[fdev[has]], fs.loc[has & fdev, "label"])
    forder = AN.select(Xf[fdev[has]], fsep)
    f10, f10_re = AN.top_k(forder, 10)

    def frame_pred(cols):
        cent = CL.centroids(Zf.loc[fdev[has], cols], fs.loc[has & fdev, "label"])
        out = CL.nearest_centroid(cent, Zf[cols])
        res = fs[["sequence", "frame", "split", "label"]].rename(columns={"label": "y_true"}).copy()
        res["pred"], res["d0"], res["d1"] = CL.NO_DECISION, np.nan, np.nan
        res.loc[out.index, ["pred", "d0", "d1"]] = out[["pred", "d0", "d1"]].values
        res["pred"] = res.pred.astype(int)
        res["n_nuclei"] = fs.n_nuclei
        return res

    add("D13", "kare", len(Xf.columns), "72 kare özeti (geçerli sütunlar)", frame_pred(list(Xf.columns)))
    add("D14", "kare", len(f10), f10, frame_pred(f10), {"readded": f10_re})

    # --- D15 ve D16 ----------------------------------------------------------------
    m15 = NucleusModel(cells, C.SHAPE + C.D15_TEXTURE)
    p15 = m15.nearest(C.SHAPE + C.D15_TEXTURE)
    n_const = int(cells.loc[cells.split == "dev", "d15_constant"].sum())
    add("D15", "çekirdek", 16, C.SHAPE + C.D15_TEXTURE, p15,
        {"d15_constant_objects": int(cells.d15_constant.sum()), "d15_constant_dev": n_const})
    d16 = CL.frame_votes(p15, frames)
    add("D16", "kare", "D15", "D15 oyları", d16)

    # --- Kayıtlar ---------------------------------------------------------------------
    selection = (stats.merge(sep, on="feature").merge(order, on="feature")
                 .merge(nm.info, on="feature", how="right"))
    selection.insert(0, "level", "çekirdek")
    for k in C.SELECT_SIZES:
        selection[f"top{k}"] = selection.feature.isin(sel[k][0]).astype(int)
    fstats = AN.class_stats(Xf[fdev[has]], fs.loc[has & fdev, "label"])
    fselection = (fstats.merge(fsep, on="feature").merge(forder, on="feature")
                  .merge(finfo, on="feature", how="right"))
    fselection.insert(0, "level", "kare")
    fselection["top10"] = fselection.feature.isin(f10).astype(int)
    selection = pd.concat([selection, fselection], ignore_index=True)
    selection.insert(0, "method", method)
    fs.insert(0, "method", method)
    return {"preds": pd.concat(preds, ignore_index=True), "metrics": pd.DataFrame(mets),
            "selection": selection, "frames": fs, "sep": sep, "order": order, "sel": sel,
            "fsep": fsep, "forder": forder, "f10": f10, "d12": best[0], "d12_cand": cand,
            "nm": nm, "m15": m15}


def preprocessing_control(method: str, cells_all: pd.DataFrame, pre_all: pd.DataFrame,
                          raw_d07: pd.DataFrame) -> pd.DataFrame:
    """Kontrol 2: maskeler sabit; D07 ham / kare min-maks / CLAHE."""
    rows = [r for r in raw_d07.to_dict("records")]
    for r in rows:
        r["preprocessing"] = "ham"
    shape = cells_all[cells_all.method == method][["sequence", "frame", "obj_id"] + C.SHAPE]
    for ver, name in (("minmax", "min-maks"), ("clahe", "CLAHE")):
        p = pre_all[(pre_all.method == method) & (pre_all.preprocessing == ver)]
        p = p.drop(columns=[c for c in C.SHAPE if c in p.columns]).merge(
            shape, on=["sequence", "frame", "obj_id"], how="left")
        nm = NucleusModel(p, C.FEATURES)
        pred = nm.nearest(C.FEATURES)
        for m in metric_rows(pred, method, "D07", "çekirdek", 24, C.FEATURES):
            m["preprocessing"] = name
            m["constant_frames"] = int(p.drop_duplicates(["sequence", "frame"]).constant_frame.sum())
            rows.append(m)
    return pd.DataFrame(rows)


def common_frames(results: dict) -> pd.DataFrame:
    """D12-D14 ve D16: iki yöntemin de karar verdiği ortak karelerde karşılaştırma."""
    rows = []
    for exp in ("D12", "D13", "D14", "D16"):
        pa = results["A"]["preds"].query("experiment == @exp")
        pb = results["B"]["preds"].query("experiment == @exp")
        mg = pa.merge(pb, on=["sequence", "frame", "split", "y_true"], suffixes=("_A", "_B"))
        mg = mg[(mg.pred_A != CL.NO_DECISION) & (mg.pred_B != CL.NO_DECISION)]
        for s in SPLITS:
            g = mg[mg.split == s]
            for m in ("A", "B"):
                r = CL.metrics(g.y_true, g[f"pred_{m}"])
                rows.append(dict(experiment=exp, split=s, method=m, common_frames=len(g), **r))
    return pd.DataFrame(rows)


def run(verbose: bool = True) -> dict:
    cells = S4.load_cells("cells")
    pre = S4.load_cells("cells_preprocessing")
    res = {m: run_method(m, cells) for m in ("A", "B")}
    preds = pd.concat([res[m]["preds"] for m in res], ignore_index=True)
    first = ["method", "experiment", "split", "sequence", "frame", "obj_id", "y_true", "pred", "d0",
             "d1", "n0", "n1", "mean_d0", "mean_d1", "reason", "n_nuclei", "source"]
    preds = preds[[c for c in first if c in preds.columns]]
    preds["pred_label"] = preds.pred.map({0: "01", 1: "02", -1: "karar yok"})
    mets = pd.concat([res[m]["metrics"] for m in res], ignore_index=True)
    sel = pd.concat([res[m]["selection"] for m in res], ignore_index=True)
    frames = pd.concat([res[m]["frames"] for m in res], ignore_index=True)
    ctrl2 = pd.concat([preprocessing_control(m, cells, pre, res[m]["metrics"].query("experiment == 'D07'"))
                       for m in res], ignore_index=True)
    common = common_frames(res)
    counts = (cells.groupby(["method", "split", "label"]).size().rename("nuclei").reset_index())
    return {"res": res, "preds": preds, "metrics": mets, "selection": sel, "frames": frames,
            "ctrl2": ctrl2, "common": common, "counts": counts}


def save_tests_only(out: dict) -> None:
    """İlk commit: ayarlar ve tahminler (test metrikleri yok)."""
    out["preds"].to_csv(C.OUT_DIR / "predictions.csv", index=False)
    out["selection"].to_csv(C.OUT_DIR / "selection.csv", index=False)
    out["frames"].to_csv(C.OUT_DIR / "frames.csv", index=False)
    out["counts"].to_csv(C.OUT_DIR / "nucleus_counts.csv", index=False)
    d12 = {m: out["res"][m]["d12"] for m in out["res"]}
    sel = {m: {f"top{k}": out["res"][m]["sel"][k][0] for k in C.SELECT_SIZES} for m in out["res"]}
    f10 = {m: out["res"][m]["f10"] for m in out["res"]}
    with open(C.WORK_DIR / "decisions.json", "w", encoding="utf-8") as f:
        json.dump({"d12_choice": d12, "nucleus_selection": sel, "frame_top10": f10}, f,
                  ensure_ascii=False, indent=2)


def save_metrics(out: dict) -> None:
    """İkinci commit: test metrikleri ve kontroller."""
    out["metrics"].to_csv(C.OUT_DIR / "metrics.csv", index=False)
    out["ctrl2"].to_csv(C.OUT_DIR / "control_preprocessing.csv", index=False)
    out["common"].to_csv(C.OUT_DIR / "metrics_common_frames.csv", index=False)
