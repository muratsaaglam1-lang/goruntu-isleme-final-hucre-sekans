"""Adım 02a: A yönteminin vize ayarı ve gerekçeli değişikliğin seçimi.

Kural (önceden belirlenmiş):
1. k ızgarası yalnızca geliştirme karelerinde (iki sekans birlikte) sayım MAE ile taranır.
   Eşitlikte RMSE, sonra küçük k.
2. Vize ayarı (A0) ve seçilen k ile A1, aynı doğrulama karelerinde karşılaştırılır.
   A1 yalnızca doğrulama MAE değerini düşürürse benimsenir. Test karelerine dokunulmaz.
Parametreler sekans etiketine göre ayrı seçilmez.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import method_a as A
from . import postprocess as PP
from . import segeval as E

K_GRID = (1.25, 1.5, 1.75, 2.0, 2.25, 2.5)


def evaluate(cfg: dict, frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in frames.itertuples():
        img = D.read_raw(r.sequence, r.frame)
        m, s, info = A.run(img, cfg)
        lab, _ = PP.objects(m)
        pm = E.pixel_metrics(lab, D.read_st(r.sequence, r.frame))
        rows.append(dict(config=cfg["name"], sequence=r.sequence, frame=r.frame, split=r.split,
                         pred=int(lab.max()), ref=int(r.n_tra), err=int(lab.max()) - int(r.n_tra),
                         dice_st=pm["dice"], C=info["C"], sigma_hat=info.get("sigma_hat", np.nan)))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(by):
        s = E.count_summary(g.err)
        s.update(dict(zip(by, key if isinstance(key, tuple) else (key,))))
        s["dice_st"] = g.dice_st.mean()
        out.append(s)
    return pd.DataFrame(out)


def run(verbose: bool = True) -> dict:
    sp = D.load_split()
    dev, val = sp[sp.split == "dev"], sp[sp.split == "val"]

    # 1) k taraması (yalnız dev)
    tune = pd.concat([evaluate(A.VIZE_DEFAULT, dev)] + [evaluate(A.noise_adaptive(k), dev) for k in K_GRID])
    tune_sum = pd.concat([summarize(tune, ["config"]).assign(sequence="01+02"),
                          summarize(tune, ["config", "sequence"])])
    cand = tune_sum[(tune_sum.sequence == "01+02") & tune_sum.config.str.startswith("A1")].copy()
    cand["k"] = [float(c.split("-")[1].split("·")[0]) for c in cand.config]
    best = cand.sort_values(["MAE", "RMSE", "k"]).iloc[0]
    k_star = float(best.k)

    # 2) Doğrulamada A0 ve A1(k*) karşılaştırması
    a0, a1 = A.VIZE_DEFAULT, A.noise_adaptive(k_star)
    valres = pd.concat([evaluate(a0, val), evaluate(a1, val)])
    val_sum = pd.concat([summarize(valres, ["config"]).assign(sequence="01+02"),
                         summarize(valres, ["config", "sequence"])])
    v0 = val_sum[(val_sum.config == a0["name"]) & (val_sum.sequence == "01+02")].MAE.iloc[0]
    v1 = val_sum[(val_sum.config == a1["name"]) & (val_sum.sequence == "01+02")].MAE.iloc[0]
    chosen = a1 if v1 < v0 else a0

    tune.to_csv(C.OUT_DIR / "method_a_tuning_frames.csv", index=False)
    tune_sum.to_csv(C.OUT_DIR / "method_a_tuning.csv", index=False)
    valres.to_csv(C.OUT_DIR / "method_a_validation_frames.csv", index=False)
    val_sum.to_csv(C.OUT_DIR / "method_a_validation.csv", index=False)
    with open(C.WORK_DIR / "method_a_chosen.json", "w", encoding="utf-8") as f:
        json.dump({"chosen": chosen, "k_star": k_star, "val_MAE_A0": v0, "val_MAE_A1": v1,
                   "vize": A.load_vize_config()}, f, ensure_ascii=False, indent=2)
    if verbose:
        cols = ["config", "sequence", "n", "MAE", "RMSE", "bias", "exact", "dice_st"]
        print("Geliştirme taraması:\n", tune_sum[cols].round(3).to_string(index=False))
        print(f"\nSeçilen k = {k_star}")
        print("\nDoğrulama karşılaştırması:\n", val_sum[cols].round(3).to_string(index=False))
        print("\nBenimsenen A ayarı:", chosen["name"])
    return {"chosen": chosen, "k_star": k_star, "tune": tune_sum, "val": val_sum}


def load_chosen() -> dict:
    with open(C.WORK_DIR / "method_a_chosen.json", encoding="utf-8") as f:
        return json.load(f)["chosen"]
