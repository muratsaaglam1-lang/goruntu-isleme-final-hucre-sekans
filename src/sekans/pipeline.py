"""Uçtan uca çalıştırma: tahminlerin kilitlenmesi ve değerlendirme (iki commit düzeni)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from . import config as C

LOCKED = ["predictions.csv", "selection.csv", "frames.csv", "split.csv"]


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock() -> dict:
    """Test tahminlerinin SHA-256 özetleri; test metrikleri bu dosyadan sonra hesaplanır."""
    man = {f: _sha(C.OUT_DIR / f) for f in LOCKED}
    man["config.json"] = _sha(C.REPO_ROOT / "config.json")
    man["locked_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    man["note"] = "Test metrikleri bu kilit dosyası oluşturulduktan sonra hesaplanmıştır."
    (C.OUT_DIR / "test_lock_manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    return man


def verify_lock() -> bool:
    man = json.loads((C.OUT_DIR / "test_lock_manifest.json").read_text(encoding="utf-8"))
    return all(_sha(C.OUT_DIR / f) == man[f] for f in LOCKED)


def until_predictions(postprocess_search: bool = True) -> None:
    from . import runinfo, step01_data, step02_method_a, step03_segment as S3, step04_features as S4
    from . import step05_classify as S5, visual_guess
    step01_data.run()
    if not (C.WORK_DIR / "visual_guess_key.csv").exists():
        visual_guess.build()
    step02_method_a.run()
    if not (C.UNET_DIR / "final" / str(C.SEED) / "best_model.pth").exists():
        raise RuntimeError("Önce UNet_Starter.ipynb dosyasını PILOT=False ile çalıştırın.")
    S3.produce_masks()
    S3.retime(3)
    if postprocess_search:
        S3.choose_postprocess()
        S3.choose_postprocess(S3.PP_GRID2, tag="_round2")
    seg = S3.segment_all()
    S3.summary(seg)
    S3.loss_causes("dev")
    S4.run()
    out = S5.run()
    S5.save_tests_only(out)
    runinfo.write_config()
    lock()


def evaluate() -> dict:
    """Test metrikleri, kontroller, bonuslar ve şekiller. Kilit doğrulanmadan çalışmaz."""
    from . import figures as FG, step03_segment as S3, step04_features as S4, step05_classify as S5
    from . import step06_controls as K
    out = S5.run()
    out["preds"].to_csv(C.WORK_DIR / "predictions_recomputed.csv", index=False)
    if not verify_lock():
        raise RuntimeError("Kilitli dosyalar değişmiş; test değerlendirmesi yapılmaz.")
    locked = pd.read_csv(C.OUT_DIR / "predictions.csv", dtype={"sequence": str})
    re = pd.read_csv(C.WORK_DIR / "predictions_recomputed.csv", dtype={"sequence": str})
    assert (locked.pred.values == re.pred.values).all(), "yeniden hesaplanan tahminler kilitliyle aynı değil"
    S5.save_metrics(out)
    for s in ("val", "test"):
        S3.loss_causes(s)  # betimsel kayıp tanısı; ayar seçimine katılmaz
    cells = S4.load_cells("cells")
    gtc = S4.load_cells("cells_gt")
    seg = pd.read_csv(C.OUT_DIR / "segmentation.csv", dtype={"sequence": str})
    res = {"metrics": out["metrics"], "ctrl2": out["ctrl2"], "common": out["common"]}
    if (C.OUT_DIR / "visual_guess.csv").exists():
        res["visual"] = K.visual_vs_d12(out["preds"])
    mt = K.gt_matches()
    mt.to_csv(C.OUT_DIR / "gt_matches.csv", index=False)
    det, bsum = K.boundary_effect(cells, gtc, mt)
    det.to_csv(C.OUT_DIR / "control_boundary_objects.csv", index=False)
    bsum.to_csv(C.OUT_DIR / "control_boundary.csv", index=False)
    pd.DataFrame([bsum.attrs["counts"]]).to_csv(C.OUT_DIR / "control_boundary_counts.csv", index=False)
    cat = K.error_catalog(out["preds"])
    res.update(boundary=bsum, boundary_counts=bsum.attrs["counts"], catalog=cat)
    res["b1"] = K.bonus_b1(cells, gtc)
    res["b2"], res["b2_table"] = K.bonus_b2(out["preds"], mt)
    res["b3"] = K.bonus_b3(cells, out["preds"].query("experiment == 'D13'"))
    res["b4"], res["b4_match"] = K.bonus_b4(out["preds"])
    seps = {m: out["res"][m]["sep"] for m in ("A", "B")}
    figs = [FG.flow(), FG.unet_curves(), FG.seg_examples(), FG.counts(seg), FG.class_distributions(cells)]
    p, pair = FG.scatter_pair(cells, seps)
    figs += [p, FG.corr_heatmap(cells), FG.rank_plot(seps), FG.confusion(out["metrics"]),
             FG.experiments(out["metrics"]), FG.preprocessing(out["ctrl2"]), FG.boundary(det),
             FG.glcm(pd.read_csv(C.OUT_DIR / "glcm_experiment.csv")), FG.error_gallery(cat)]
    p, vote = FG.votes_example(out["preds"])
    figs.append(p)
    pd.DataFrame(pair).to_csv(C.OUT_DIR / "scatter_pair.csv", index=False)
    pd.DataFrame([vote]).to_csv(C.OUT_DIR / "vote_example.csv", index=False)
    res.update(figs=figs, pair=pair, vote=vote, out=out)
    return res
