# Hücre Çekirdeklerinden Görüntü Sekansını Belirleme

**Görüntü İşleme — Yüksek Lisans Final Projesi (2026–2027 Güz)**
Öğrenci: **Murat Sağlam** (264327008) · Veri: Cell Tracking Challenge **Fluo-N2DH-GOWT1** (01 ve 02)

Bir floresan mikroskopi karesinin 01 mi 02 mi sekansından geldiği, tek tek çekirdeklerden ve karedeki
bütün çekirdeklerden çıkarılan özniteliklerle tahmin edilir. İki segmentasyon yöntemi paralel çalıştırılır:

* **A** — vizedeki klasik yöntem (Gaussian 9×9 → log → adaptif Gauss eşik → open/close/doldurma),
  Sequence 02'deki gürültü sorununa karşı gürültüye uyarlanan eşik ofsetiyle (C = −1,5·σ̂).
* **B** — `UNet_Starter.ipynb` ile sıfırdan eğitilen U-Net (ST maskeleriyle, PILOT=False).

Her iki yöntemin maskeleri aynı son işlemden geçer, her çekirdekten aynı 24 öznitelik çıkarılır ve
her yöntem için 16 deney (D01–D16) çalıştırılır: toplam 32 ana deney.

## Veri seti

* Sayfa: <https://celltrackingchallenge.net/2d-datasets/>
* Eğitim arşivi: <https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip>
* Arşiv `data/` klasörüne açılır: `data/Fluo-N2DH-GOWT1/{01,02,01_GT,02_GT,01_ST,02_ST}`.
* Ham görüntüler, maskeler ve görüntü içeren şekiller depoya **yüklenmez** (`.gitignore`).

## Tekrarlanabilirlik

* **Seed:** öğrenci numarasının son 5 hanesi + 2026 = `27008 + 2026 = 29034` (U-Net eğitimi,
  karıştırma, görsel tahmin ve GLCM alt küme seçimi).
* **Bölünme** (`outputs/split.csv`): test 000–016, doğrulama 022–037, geliştirme 043–091;
  017–021 ve 038–042 tampon. Toplam 34 test, 32 doğrulama, 98 geliştirme karesi. İki yöntem aynı
  dosyayı kullanır.
* **Donanım:** AMD Ryzen 5 5500, 32 GB RAM, NVIDIA GeForce RTX 4060 (8 GB), Windows 11.
* **Yazılım:** Python 3.14.11, PyTorch 2.14.1 (CUDA 13.0), NumPy 2.5.5, SciPy 1.18.1,
  scikit-image 0.26.0, OpenCV 5.1.0, pandas 3.1.2 (`requirements.txt`, `config.json`).

## Kurulum ve çalıştırma

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # GPU; CPU için: pip install torch
pip install -r requirements.txt
# veri arşivini data/ altına açın (UNet_Starter.ipynb arşivi otomatik indirmeyi de dener)
```

Çalıştırma sırası (yönerge sayfa 14):

| Sıra | Dosya | İşlem | Çıktı |
|---|---|---|---|
| 1 | `UNet_Starter.ipynb` | Önce `PILOT=True`, sonra `PILOT=False` ile temiz oturumda U-Net eğitimi | `unet/final/29034/` (ağırlık, eğitim kaydı, 164 ikili maske) |
| 2 | `main.ipynb` §01 | Envanter, zaman blokları, GT kapsamı, iz kesişimleri | `split.csv`, `gt_coverage.csv`, `track_overlap.csv` |
| 3 | `main.ipynb` §02 | Görsel tahmin, A yöntemi seçimi, U-Net kaydı | `visual_guess.csv`, `method_a_*.csv`, `training.csv` |
| 4 | `main.ipynb` §03–04 | Maskeler, son işlem, segmentasyon ölçütleri, öznitelikler | `segmentation.csv`, `cells.csv` |
| 5 | `main.ipynb` §05 | Seçim, D01–D16 test tahminleri, `config.json`, test kilidi → **commit 1** | `predictions.csv`, `selection.csv`, `frames.csv` |
| 6 | `main.ipynb` §06 | Test metrikleri, kontroller, bonuslar, şekiller → **commit 2** | `metrics.csv`, `control_*.csv`, `bonus_*.csv`, `figures/` |

Komut satırı alternatifi: `python run_all.py --stage predictions` ve `python run_all.py --stage evaluate`.

## Test güvenliği

1. Bütün ayarlar (A yönteminin k değeri, son işlem, öznitelik seçimleri, D12 kuralı) yalnızca
   geliştirme ve doğrulama verisiyle belirlenir.
2. `pipeline.lock()` test tahminlerinin ve `config.json` dosyasının SHA-256 özetlerini
   `outputs/test_lock_manifest.json` dosyasına yazar. `pipeline.evaluate()` kilidi doğrulamadan ve
   tahminleri yeniden üretip kilitli dosyayla karşılaştırmadan test metriklerini hesaplamaz.
3. Kilit ve test metrikleri iki ayrı commit ile yüklenir.

## Dosyalar

| Dosya / klasör | İçerik |
|---|---|
| `main.ipynb` | Klasik yöntem, analizler ve otomatik deney döngüsü (çıktıları temizlenmiş) |
| `UNet_Starter.ipynb` | Öğretim elemanının başlangıç defteri; yalnızca seed, veri yolu ve çıktı klasörü uyarlandı |
| `src/sekans/` | Modüller: `data`, `method_a`, `postprocess`, `segeval`, `features`, `analysis`, `classify`, `step01…06`, `figures`, `pipeline` |
| `config.json` | Fiilen kullanılan bütün parametreler, seçimler ve yazılım sürümleri |
| `outputs/split.csv` | Sekans, kare, veri grubu, tampon, GT/ST/TRA ve anotasyon kapsamı, vize rolü |
| `outputs/training.csv` | U-Net epoch kaydı |
| `outputs/segmentation.csv` | Kare bazlı segmentasyon (ST, GT), sayım, nesne hataları ve süre |
| `outputs/cells.csv`, `frames.csv`, `selection.csv` | Çekirdek öznitelikleri, kare özetleri (72), istatistikler ve seçimler |
| `outputs/predictions.csv`, `metrics.csv` | Deney tahminleri ve toplu metrikler |
| `figures/` | Ham görüntü içermeyen grafikler |

`best_model.pth` dosyası ve ham görüntü içeren şekiller (`report_figures/`) yalnızca özel teslimde paylaşılır.
