"""config.json: deneylerde fiilen kullanılan bütün ayarlar, seçimler ve yazılım sürümleri."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone

import pandas as pd

from . import config as C


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions() -> dict:
    import cv2, matplotlib, numpy, scipy, skimage, tifffile, torch
    v = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
         "scikit-image": skimage.__version__, "opencv": cv2.__version__, "pandas": pd.__version__,
         "matplotlib": matplotlib.__version__, "tifffile": tifffile.__version__, "torch": torch.__version__,
         "os": platform.platform()}
    if torch.cuda.is_available():
        v["gpu"] = torch.cuda.get_device_name(0)
        v["cuda"] = torch.version.cuda
    return v


def write_config() -> dict:
    W = C.WORK_DIR
    a = json.loads((W / "method_a_chosen.json").read_text(encoding="utf-8"))
    pp = json.loads((W / "postprocess_chosen.json").read_text(encoding="utf-8"))
    dec = json.loads((W / "decisions.json").read_text(encoding="utf-8"))
    unet = json.loads((C.UNET_DIR / "final" / str(C.SEED) / "config.json").read_text(encoding="utf-8"))
    timing = pd.read_csv(W / "mask_timing.csv")
    sp = pd.read_csv(C.OUT_DIR / "split.csv", dtype={"sequence": str})
    dev = sp[sp.split == "dev"]
    zip_path = C.REPO_ROOT / "data" / "Fluo-N2DH-GOWT1.zip"
    cfg = {
        "student": {"name": C.STUDENT_NAME, "student_no": C.STUDENT_NO},
        "seed": C.SEED,
        "seed_rule": "öğrenci numarasının son beş hanesi + 2026 = 27008 + 2026",
        "dataset": {"name": "Fluo-N2DH-GOWT1 (Cell Tracking Challenge eğitim arşivi)", "url": C.DATASET_URL,
                    "zip_sha256": _sha256(zip_path) if zip_path.exists() else None,
                    "class_labels": {"01": 0, "02": 1}},
        "split": {"test": list(C.TEST_RANGE), "val": list(C.VAL_RANGE), "dev": list(C.DEV_RANGE),
                  "buffer": [[17, 21], [38, 42]],
                  "frames": sp.groupby("split").size().to_dict()},
        "method_A": {
            "start_point_vize": a["vize"],
            "chosen": a["chosen"],
            "change": "C = -k * sigma_hat (MAD tabanlı gürültü kestirimi, kare başına); k dev'de seçildi",
            "k_grid": [1.25, 1.5, 1.75, 2.0, 2.25, 2.5], "k_star": a["k_star"],
            "val_MAE_A0_vize": a["val_MAE_A0"], "val_MAE_A1": a["val_MAE_A1"],
        },
        "method_B_unet": {**unet, "starter_changes": ["SON_BES='27008'", "ROOT=data/Fluo-N2DH-GOWT1",
                                                      "OUT=unet/final/<seed>"],
                          "mask_source": "unet/final/29034/binary/*.png (255 ön plan)",
                          "png_reproduction_identical_frames": int(timing.B_png_match.sum()),
                          "png_reproduction_max_pixel_diff": int(timing.B_pixel_diff.max())},
        "postprocess_common": pp,
        "postprocess_selection_rule": "dev'de A ve B sayım MAE ortalaması en düşük; eşitlikte basit ayar",
        "feature_exclusion": "kenara değen nesneler son işlemde çıkarılır (A ve B aynı kural)",
        "features": {
            "first_order": C.FIRST_ORDER, "shape": C.SHAPE, "texture": C.TEXTURE,
            "hist_bins": C.HIST_BINS, "intensity_range_dev": [float(dev.int_min.min()), float(dev.int_max.max())],
            "std_ddof_pixels_frames_scaling": 0, "std_ddof_fisher_cohen": 1,
            "skew_kurtosis": "scipy bias=False, kurtosis fisher=True", "entropy": "log2, 256 kutu, p>0",
            "connectivity": 8, "perimeter": "skimage regionprops perimeter",
            "circularity": "4*pi*A/P^2 (P=0 -> NA)", "axis_ratio": "major/minor (minor=0 -> NA)",
            "glcm": {"levels": C.GLCM_LEVELS, "distance": C.GLCM_DISTANCE, "angles": list(C.GLCM_ANGLES),
                     "pairs": "iki ucu da çekirdek içinde", "symmetric": True, "normalized": True,
                     "quantization": "q = min(L-1, floor(L*x)), x = (clip(v, lo, hi) - lo) / (hi - lo)",
                     "angle_average": "geçerli yönler eşit ağırlık", "experiment_grid": C.GLCM_GRID},
            "d15": "x' = (x - m) / (M - m) çekirdek içinde; q = min(31, floor(32 x')); M = m -> NA, dev medyanı",
            "preprocessing_control": {"minmax": "kare min-maks [0,1], sabit kare 0",
                                      "clahe": {"clipLimit": C.CLAHE_CLIP, "tileGridSize": list(C.CLAHE_TILE),
                                                "input": "round(255 * minmax) uint8", "output": "/255"}},
        },
        "selection": {"spearman_limit": C.SPEARMAN_LIMIT, "eps": C.EPS, "sizes": list(C.SELECT_SIZES),
                      "nucleus": dec["nucleus_selection"], "frame_top10": dec["frame_top10"],
                      "d12_choice": dec["d12_choice"],
                      "d12_rule": "doğrulamada kare oyu dengeli doğruluk; eşitlikte daha az özellik"},
        "decision_rules": {"nearest_centroid": "Öklid, standart z puanı, eşitlikte sınıf 0",
                           "D11": "iki dev sınıf ortalamasının orta noktası",
                           "vote": "çoğunluk; eşitlikte ortalama merkez uzaklığı küçük; o da eşitse 0",
                           "no_nuclei_frame": "karar yok"},
        "visual_guess": {"per_sequence": C.VISUAL_GUESS_PER_SEQ, "source": "doğrulama", "seed": C.SEED},
        "software": versions(),
        "written_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (C.REPO_ROOT / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg
