"""Final projesinin sabitleri, yolları ve ortak ölçüm ayarları.

Bütün sayısal ayarlar burada tutulur ve ``config.json`` dosyasına yazılır.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Öğrenci / tekrarlanabilirlik -----------------------------------------
STUDENT_NAME = "Murat Sağlam"
STUDENT_NO = "264327008"
SON_BES = STUDENT_NO[-5:]
SEED = int(SON_BES) + 2026  # 27008 + 2026 = 29034

# --- Yollar ---------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CTC_DATA_DIR", REPO_ROOT / "data" / "Fluo-N2DH-GOWT1"))
DATASET_URL = "https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip"
OUT_DIR = REPO_ROOT / "outputs"            # GitHub'a gidecek CSV / JSON çıktıları
FIG_DIR = REPO_ROOT / "figures"            # ham görüntü içermeyen grafikler
REPORT_FIG_DIR = REPO_ROOT / "report_figures"  # ham görüntü içeren şekiller (yalnız özel teslim)
WORK_DIR = REPO_ROOT / "work"              # maskeler, etiketler, ara dosyalar (GitHub dışı)
UNET_DIR = REPO_ROOT / "unet"              # U-Net çıktıları (UNet_Starter.ipynb yazar)
VIZE_DIR = REPO_ROOT.parent / "MuratSaglam" / "Murat" / "hucre-sayimi"

SEQUENCES = ("01", "02")
CLASS_OF = {"01": 0, "02": 1}  # sınıf etiketi: 01 -> 0, 02 -> 1
N_FRAMES = 92

# --- Zaman blokları (yönerge sayfa 2) ----------------------------------------
TEST_RANGE = (0, 16)
VAL_RANGE = (22, 37)
DEV_RANGE = (43, 91)


def split_of(frame: int) -> str:
    if TEST_RANGE[0] <= frame <= TEST_RANGE[1]:
        return "test"
    if VAL_RANGE[0] <= frame <= VAL_RANGE[1]:
        return "val"
    if DEV_RANGE[0] <= frame <= DEV_RANGE[1]:
        return "dev"
    return "buffer"


# --- Nesne kuralları (A ve B için ortak, önceden belirlenmiş) -----------------
MIN_AREA = 300          # px; vizedeki alan eşiği
CLEAR_BORDER = True     # görüntü kenarına değen nesneler çıkarılır (TRA politikası, vize)
CONNECTIVITY = 8

# --- Öznitelik ayarları (yönerge sayfa 5-6) -----------------------------------
HIST_BINS = 256
GLCM_LEVELS = 32
GLCM_DISTANCE = 1
GLCM_ANGLES = (0, 45, 90, 135)
GLCM_GRID = [(16, 1), (16, 2), (32, 1), (32, 2)]  # GLCM deneyi: (L, d)
GLCM_SUBSET_PER_SEQ = 5                            # GLCM deneyi için sekans başına dev karesi
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
SPEARMAN_LIMIT = 0.90
EPS = 1e-12
SELECT_SIZES = (10, 5, 3, 1)
VISUAL_GUESS_PER_SEQ = 5

FIRST_ORDER = ["mean", "median", "std", "min", "max", "skewness", "kurtosis", "entropy"]
SHAPE = ["area", "perimeter", "circularity", "eccentricity", "solidity",
         "major_axis", "minor_axis", "axis_ratio"]
TEXTURE = ["contrast", "dissimilarity", "homogeneity", "energy", "asm",
           "correlation", "joint_entropy", "max_prob"]
FEATURES = FIRST_ORDER + SHAPE + TEXTURE
D15_TEXTURE = [f"n_{t}" for t in TEXTURE]  # çekirdek içi normalize doku

# Türkçe adlar (tablolar ve grafikler için)
FEATURE_TR = {
    "mean": "Ortalama", "median": "Medyan", "std": "Standart sapma", "min": "Minimum",
    "max": "Maksimum", "skewness": "Çarpıklık", "kurtosis": "Basıklık", "entropy": "Entropi",
    "area": "Alan", "perimeter": "Çevre", "circularity": "Dairesellik",
    "eccentricity": "Dış merkezlik", "solidity": "Doluluk", "major_axis": "Büyük eksen",
    "minor_axis": "Küçük eksen", "axis_ratio": "Eksen oranı", "contrast": "Kontrast",
    "dissimilarity": "Farklılık", "homogeneity": "Homojenlik", "energy": "Enerji",
    "asm": "ASM", "correlation": "Korelasyon", "joint_entropy": "Ortak entropi",
    "max_prob": "En yüksek olasılık",
}


def ensure_dirs() -> None:
    for d in (OUT_DIR, FIG_DIR, REPORT_FIG_DIR, WORK_DIR):
        d.mkdir(parents=True, exist_ok=True)
