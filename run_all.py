"""Komut satırından tüm final projesini çalıştırır (main.ipynb'ye alternatif).

    python run_all.py --stage predictions   # adım 01-05: split -> A/B -> öznitelik -> D01-D16 tahminleri
    python run_all.py --stage evaluate      # adım 06: test metrikleri, kontroller, bonuslar, şekiller

U-Net eğitimi ayrıca UNet_Starter.ipynb ile yapılır (PILOT=False); bu betik eğitilmiş modeli kullanır.
Görsel tahminler main.ipynb içindeki ilgili hücreyle kaydedilir.
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from sekans import pipeline  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["predictions", "evaluate", "all"], default="all")
    a = ap.parse_args()
    if a.stage in ("predictions", "all"):
        pipeline.until_predictions()
    if a.stage in ("evaluate", "all"):
        pipeline.evaluate()
