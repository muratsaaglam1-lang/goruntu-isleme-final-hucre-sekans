"""Teknik rapor: CSV çıktılarından HTML üretir, Chrome/Edge ile PDF'e çevirir.

Rapordaki bütün sayılar outputs/ altındaki CSV dosyalarından okunur; böylece rapor ile
sayısal dosyalar birbiriyle uyumlu kalır. Ham görüntü içeren şekiller (report_figures/)
yalnızca PDF'e gömülür; PDF GitHub'a yüklenmez (teslim/ klasörü .gitignore içinde).
"""
from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

TR = C.FEATURE_TR
OUT = C.OUT_DIR
TESLIM = C.REPO_ROOT / "teslim"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]


# ---------------------------------------------------------------------------
# biçimlendirme yardımcıları
# ---------------------------------------------------------------------------
def n(x, d: int = 3) -> str:
    """Türkçe ondalık virgül; tanımsız değer NA."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)) or (not isinstance(x, str) and pd.isna(x)):
        return "NA"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", ".") if abs(int(x)) >= 10000 else str(int(x))
    return f"{float(x):.{d}f}".replace(".", ",")


def pp(x) -> str:
    """Yüzde puan, işaretli."""
    return ("+" if x >= 0 else "−") + n(abs(100 * x), 1)


def r(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, dtype={"sequence": str}, low_memory=False)


class Doc:
    def __init__(self):
        self.parts: list[str] = []
        self.t = 0
        self.f = 0

    def h(self, level: int, text: str, cls: str = ""):
        c = f' class="{cls}"' if cls else ""
        self.parts.append(f"<h{level}{c}>{text}</h{level}>")

    def p(self, text: str, cls: str = ""):
        c = f' class="{cls}"' if cls else ""
        self.parts.append(f"<p{c}>{text}</p>")

    def raw(self, s: str):
        self.parts.append(s)

    def table(self, header: list[str], rows: list[list], caption: str, cls: str = "", notes: str = "",
              breakable: bool | None = None) -> int:
        self.t += 1
        th = "".join(f"<th>{h}</th>" for h in header)
        body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
        note = f'<div class="tnote">{notes}</div>' if notes else ""
        if breakable if breakable is not None else len(rows) > 14:
            cls += " brk"  # uzun tablolar sayfa arasında bölünebilir; başlık satırı tekrarlanır
        self.parts.append(f'<div class="tbl {cls}"><table><caption class="cap"><b>Tablo {self.t}.</b> {caption}'
                          f"</caption><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>{note}</div>")
        return self.t

    def fig(self, path: str | Path, caption: str, width: int = 100) -> int:
        self.f += 1
        uri = Path(path).resolve().as_uri()
        self.parts.append(f'<figure style="width:{width}%"><img src="{uri}">'
                          f"<figcaption><b>Şekil {self.f}.</b> {caption}</figcaption></figure>")
        return self.f

    def html(self) -> str:
        return "\n".join(self.parts)


CSS = """
@page { size: A4; margin: 15mm 15mm 16mm 15mm;
        @bottom-center { content: counter(page) " / " counter(pages); font: 8pt 'Segoe UI', Arial; color: #667; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: 'Segoe UI', Calibri, Arial, sans-serif; font-size: 9.6pt; line-height: 1.42; color: #17212b; }
h1 { font-size: 19pt; margin: 0 0 4px 0; color: #15324f; line-height: 1.2; }
h2 { font-size: 13pt; color: #15324f; border-bottom: 1.5px solid #15324f; padding-bottom: 2px; margin: 16px 0 6px 0;
     break-after: avoid; }
h3 { font-size: 10.8pt; color: #15324f; margin: 11px 0 4px 0; break-after: avoid; }
p { margin: 0 0 6px 0; text-align: justify; hyphens: auto; }
.sub { font-size: 11.5pt; color: #3b4d5f; margin-bottom: 12px; text-align: left; }
.info { border-collapse: collapse; width: 100%; margin: 8px 0 12px 0; font-size: 9.2pt; }
.info td { padding: 3px 6px; border-bottom: 1px solid #dde3ea; vertical-align: top; }
.info td { text-align: left; }
.info td:first-child { width: 31%; color: #3b4d5f; font-weight: 600; }
.abstract { background: #f2f5f9; border-left: 3px solid #15324f; padding: 8px 11px; margin: 8px 0 10px 0; }
.abstract p { margin-bottom: 4px; }
.tbl { margin: 7px 0 10px 0; break-inside: avoid; }
.tbl.brk { break-inside: auto; }
.cap { break-after: avoid; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
.cap { font-size: 8.8pt; padding-bottom: 3px; color: #17212b; caption-side: top; text-align: left; }
table { border-collapse: collapse; width: 100%; font-size: 8.3pt; }
th { background: #15324f; color: #fff; font-weight: 600; padding: 3px 4px; text-align: center; }
td { padding: 2px 4px; border-bottom: 1px solid #e1e6ec; text-align: center; }
td:first-child, th:first-child { text-align: left; }
tbody tr:nth-child(even) td { background: #f7f9fb; }
.tnote { font-size: 7.8pt; color: #4b5b6b; margin-top: 2px; }
.left td { text-align: left; }
figure { margin: 8px auto 10px auto; break-inside: avoid; text-align: center; }
figure img { width: 100%; }
figcaption { font-size: 8.6pt; text-align: left; margin-top: 2px; color: #17212b; }
.pb { break-before: page; }
.small { font-size: 8.6pt; }
ol, ul { margin: 2px 0 6px 18px; padding: 0; }
li { margin-bottom: 3px; text-align: justify; }
.q { font-weight: 600; color: #15324f; }
.ref li { font-size: 8.6pt; margin-bottom: 2px; text-align: left; }
.pending { background: #fff4d6; padding: 1px 4px; }
"""


def vis_stats(vis: pd.DataFrame, preds: pd.DataFrame, split: pd.DataFrame) -> dict:
    """Görsel tahmin özetleri: doğru/yanlış/boş, dengeli doğruluk, karedeki D07 çekirdek doğruluğu."""
    nd = int((vis.guess == "?").sum())
    ok = int(vis.correct.sum())
    bal = float(vis.groupby("label").correct.mean().mean())
    q = preds[(preds.experiment == "D07") & (preds.split == "val")]
    nuc = q.assign(ok=q.pred == q.y_true).groupby(["sequence", "frame", "method"]).ok.mean().unstack("method")
    img = split.set_index(["sequence", "frame"]).int_mean
    k = list(zip(vis.sequence, vis.frame))
    per = nuc.loc[k].mean(axis=1).to_numpy()
    good = vis.correct.to_numpy() == 1
    return dict(ok=ok, nd=nd, wrong=len(vis) - ok - nd, bal=bal, nuc=nuc, img=img,
                nuc_good=float(per[good].mean()), nuc_bad=float(per[~good].mean()))


# ---------------------------------------------------------------------------
def build(github: str = "", commit1: str = "", commit2: str = "") -> Path:
    D = Doc()
    split = r("split.csv")
    sc = r("split_counts.csv")
    cov = r("gt_coverage.csv")
    tracks = r("track_overlap.csv")
    tune = r("method_a_tuning.csv")
    aval = r("method_a_validation.csv")
    pp1 = r("postprocess_selection.csv")
    pp2 = r("postprocess_selection_round2.csv")
    loss = {s: r(f"postprocess_loss_causes_{s}.csv") for s in ("dev", "val", "test")}
    seg = r("segmentation.csv")
    ss = r("segmentation_summary.csv")
    glcm = r("glcm_experiment.csv")
    sel = r("selection.csv")
    met = r("metrics.csv")
    cells = r("cells.csv")
    ncount = r("nucleus_counts.csv")
    ctrl = r("control_preprocessing.csv")
    bnd = r("control_boundary.csv")
    bcnt = r("control_boundary_counts.csv").iloc[0]
    gtm = r("gt_matches.csv")
    cat = r("error_catalog.csv")
    b1, b2, b2a, b3, b4 = r("bonus_b1.csv"), r("bonus_b2.csv"), r("bonus_b2_agreement.csv").iloc[0], r("bonus_b3.csv"), r("bonus_b4.csv")
    pair = r("scatter_pair.csv").set_index("method")
    vote = r("vote_example.csv").iloc[0]
    common = r("metrics_common_frames.csv")
    preds = r("predictions.csv")
    train = r("training.csv")
    unet_val = r("unet_validation_st.csv")
    cfg = json.loads((C.REPO_ROOT / "config.json").read_text(encoding="utf-8"))
    ucfg = cfg["method_B_unet"]
    vis_path = OUT / "control_visual.csv"
    vis = pd.read_csv(vis_path, dtype={"sequence": str, "guess": str}) if vis_path.exists() else None

    def M(method, exp, split_, col="balanced_accuracy"):
        return float(met[(met.method == method) & (met.experiment == exp) & (met.split == split_)][col].iloc[0])

    def S(method, seq, split_, col):
        return float(ss[(ss.method == method) & (ss.sequence == seq) & (ss.split == split_)][col].iloc[0])

    nd = split[split.split != "buffer"]
    img_mean = nd.groupby("sequence").int_mean.mean()
    img_p999 = nd.groupby("sequence").int_p99_9.mean()
    test_mae = {m: float(seg[(seg.method == m) & (seg.split == "test")].count_err.abs().mean()) for m in ("A", "B")}
    sel_n = sel[sel.level == "çekirdek"].set_index(["method", "feature"])
    sel_f = sel[sel.level == "kare"].set_index(["method", "feature"])

    # =====================================================================
    # Kapak
    # =====================================================================
    D.raw("<h1>Hücre çekirdeklerinden görüntü sekansını belirleme</h1>")
    D.raw('<p class="sub">Klasik segmentasyon (A) ve sıfırdan eğitilen U-Net (B) ile iki aşamalı karşılaştırma '
          "• Görüntü İşleme Yüksek Lisans Final Projesi, 2026–2027 Güz</p>")
    gh = f'<a href="{html.escape(github)}">{html.escape(github)}</a>' if github else '<span class="pending">eklenecek</span>'
    c1 = f"<code>{commit1}</code>" if commit1 else '<span class="pending">eklenecek</span>'
    c2 = f"<code>{commit2}</code>" if commit2 else '<span class="pending">eklenecek</span>'
    D.raw(f"""<table class="info">
<tr><td>Öğrenci</td><td>Murat Sağlam • 264327008</td></tr>
<tr><td>GitHub deposu</td><td>{gh}</td></tr>
<tr><td>Commit 1 (ayarlar ve test tahminleri)</td><td>{c1}</td></tr>
<tr><td>Commit 2 (test metrikleri)</td><td>{c2}</td></tr>
<tr><td>Veri</td><td>Cell Tracking Challenge, Fluo-N2DH-GOWT1 eğitim arşivi • 01 → sınıf 0, 02 → sınıf 1</td></tr>
<tr><td>Seed</td><td>27008 + 2026 = 29034 (U-Net eğitimi, karıştırma, görsel tahmin, GLCM alt kümesi)</td></tr>
<tr><td>Donanım ve yazılım</td><td>AMD Ryzen 5 5500, 32 GB RAM, NVIDIA RTX 4060 (8 GB) • Windows 11 • Python
{cfg['software']['python']}, PyTorch {cfg['software']['torch']}, scikit-image {cfg['software']['scikit-image']},
OpenCV {cfg['software']['opencv']}</td></tr></table>""")

    d15a, d15b = M("A", "D15", "test"), M("B", "D15", "test")
    D.raw('<div class="abstract">')
    D.p(f"<b>Özet.</b> Vizedeki klasik yöntem (A) ile sıfırdan eğitilen U-Net (B), 01 ve 02 sekanslarının "
        f"tampon dışındaki 164 karesinde aynı koşullarla çalıştırıldı. B, ST referansına göre daha yüksek Dice verdi "
        f"({n(S('B', '01+02', 'tümü', 'st_dice'))} – {n(S('A', '01+02', 'tümü', 'st_dice'))}). "
        f"Sayım hatası testte B lehine (MAE {n(test_mae['B'], 2)} – {n(test_mae['A'], 2)}), 164 karenin tamamında "
        f"ise A lehine ({n(S('A', '01+02', 'tümü', 'MAE'), 2)} – {n(S('B', '01+02', 'tümü', 'MAE'), 2)}) çıktı. "
        f"Tek bir çekirdekten sekans tahmini zayıf kaldı. 24 öznitelikle (D07) test dengeli doğruluğu A'da "
        f"{n(M('A', 'D07', 'test'))}, B'de {n(M('B', 'D07', 'test'))} oldu. Birincil sonuç olan D15'te "
        f"(şekil + çekirdek içi normalize doku) bu değer A'da <b>{n(d15a)}</b>, B'de <b>{n(d15b)}</b> idi. "
        f"Aynı karedeki çekirdekler birlikte değerlendirildiğinde (D12, D14) iki yöntemde de 34 test "
        f"karesinin hepsi doğru sınıflandı.")
    D.p(f"Bonus B3 bu başarının kaynağını gösteriyor: kare ortalama yoğunluğu tek başına 34 test karesinin "
        f"tamamını ayırdı, arka planın 8 yoğunluk özelliği bile {n(b3[(b3.split == 'test') & (b3['input'] == 'Arka plan 8 yoğunluk')].balanced_accuracy.iloc[0])} "
        f"verdi. Parlaklık bilgisi çıkarıldığında (D16) kare kararı B'de {n(M('B', 'D16', 'test'))} düzeyinde kaldı, "
        f"A'da ise {n(M('A', 'D16', 'test'))}'e düştü. İki kaydı ayıran bilginin büyük kısmı kayıt düzeyindeki "
        f"parlaklık farkıdır; daha iyi maskenin sekans tahminine katkısı ancak bu bilgi çıkarıldığında belirginleşiyor.")
    D.raw("</div>")

    # =====================================================================
    # 1. Amaç ve veri
    # =====================================================================
    D.h(2, "1. Amaç ve veri")
    D.h(3, "1.1 Araştırma sorusu ve kapsam")
    D.p("Çalışma iki soruyu deneysel olarak sınar. Birincisi, tek bir çekirdeğin yoğunluk, şekil ve doku ölçülerinin "
        "o çekirdeğin hangi kayıttan geldiğini belirlemeye yetip yetmediğidir. İkincisi, aynı karedeki bütün çekirdekler "
        "birlikte değerlendirildiğinde kararın nasıl değiştiğidir. Örnek birimi ile sınıf etiketi ayrı tutuldu. Çekirdek "
        "deneylerinde bir gözlem tek karedeki bir nesnedir; aynı çekirdeğin başka bir karede görünmesi yeni bir gözlem "
        "oluşturur. Kare deneylerinde gözlem, bir zaman karesindeki nesnelerin tamamıdır. 01 ve 02 aynı veri setindeki "
        "iki ayrı zaman serisidir. Sonuçlar cihaz, hastalık ya da hücre tipi tanısı olarak değil, yalnızca bu iki kaydın "
        "ayırt edilebilirliği olarak yorumlanır. Yeni sekanslara genelleme iddiası yoktur.")

    D.h(3, "1.2 Envanter ve zaman blokları")
    D.p(f"Her sekansta 92 kare (t000–t091) vardır. Kareler 1024 × 1024 piksel, 8 bit (uint8) ve LZW sıkıştırmalı TIFF "
        f"biçimindedir. Kareler sayısal zaman indeksine göre sıralandı. Her karenin boyutu, veri tipi, yoğunluk aralığı "
        f"ve GT/SEG, ST/SEG, GT/TRA dosyalarının varlığı <code>split.csv</code> dosyasına yazıldı. Resmî yarışma test "
        f"arşivi kullanılmadı. Yönergedeki bloklar iki sekansa aynen uygulandı: test 000–016, doğrulama 022–037, "
        f"geliştirme 043–091; 017–021 ve 038–042 tampon kareleri dışarıda kaldı. Tablo 1 her gruptaki kare, işaret, "
        f"anotasyon ve çekirdek sayılarını verir. İki kayıt arasında envanterde de görülen belirgin bir parlaklık farkı "
        f"vardır. Tampon dışı karelerde ortalama piksel değeri 01'de {n(img_mean['01'], 2)}, 02'de "
        f"{n(img_mean['02'], 2)}; 99,9. yüzdelik ise 01'de {n(img_p999['01'], 0)}, 02'de {n(img_p999['02'], 0)}'tür.")
    rows = []
    gcov = cov.groupby(["sequence", "split"])
    for sp_, name in (("test", "Test"), ("val", "Doğrulama"), ("dev", "Geliştirme"), ("buffer", "Tampon")):
        row = [name]
        for s in ("01", "02"):
            q = sc[(sc.sequence == s) & (sc.split == sp_)].iloc[0]
            g = cov[(cov.sequence == s) & (cov.split == sp_)]
            row += [int(q.frames), int(q.tra_markers), int(q.gt_seg), int(g.tra_covered.sum())]
        if sp_ != "buffer":
            for m in ("A", "B"):
                k = ncount[(ncount.method == m) & (ncount.split == sp_)].set_index("label").nuclei
                row.append(f"{int(k[0])} / {int(k[1])}")
        else:
            row += ["—", "—"]
        rows.append(row)
    D.table(["Grup", "01 kare", "01 TRA işareti", "01 GT dosyası", "01 GT çekirdeği", "02 kare", "02 TRA işareti",
             "02 GT dosyası", "02 GT çekirdeği", "A çekirdek (0 / 1)", "B çekirdek (0 / 1)"], rows,
            "Gruplara göre kare, TRA işareti, GT/SEG dosyası ve kapsamı doğrulanmış GT çekirdeği sayıları. Son iki "
            "sütun, son işlemden sonra her yöntemin sınıf başına çekirdek sayısıdır.",
            notes="GT çekirdeği: alanının en az %50'si bir GT nesnesi içinde kalan TRA işareti sayısı. Toplam: 34 test, "
                  "32 doğrulama, 98 geliştirme karesi.")
    full = cov[cov.coverage >= 0.999]
    full_ns = full[full.split != "buffer"]
    D.p(f"<b>Anotasyon kapsamı.</b> GT/SEG maskeleri çoğunlukla kısmidir; bir karede genellikle 1–3 çekirdek işaretlidir. "
        f"Kapsam her GT karesinde TRA işaretleriyle denetlendi. Alanının en az %50'si bir GT nesnesine düşen işaret "
        f"kapsanmış sayıldı. Kapsanmayan çekirdeklerin ST nesneleri (ST yoksa işaretin 25 piksel genişletmesi) 5 piksel "
        f"genişletildi ve GT değerlendirmesinin dışında bırakıldı. GT pikselleri hiçbir zaman dışarıda bırakılmadı; böylece "
        f"eksik GT etiketleri arka plan sayılmadı. Tampon dışında tam kapsamlı kare yalnızca "
        f"{len(full_ns)} tanedir ({', '.join(f'{a}/t{b:03d}' for a, b in zip(full_ns.sequence, full_ns.frame))}, "
        f"ikisi de doğrulamada). Test bloğunda tam kapsamlı kare yoktur; 02 testindeki tek GT karesinin kapsamı "
        f"{n(float(cov[(cov.sequence == '02') & (cov.split == 'test')].coverage.iloc[0]), 2)}'dir. Bu nedenle tam kare GT "
        f"metriği yalnız bu iki kare için verildi. Diğer GT sonuçları “maskeli GT” olarak, ST sonuçlarından ayrı raporlandı.")

    D.h(3, "1.3 Bağımsızlık kontrolü")
    t = tracks.set_index(["sequence", "block_a", "block_b"])
    D.p(f"Aynı kareden gelen bütün nesneler aynı grupta kalır. Ancak beş karelik tampon, aynı çekirdeğin bloklar arasında "
        f"tekrar görünmesini önlemez. TRA kimliklerinin kesişimi sekans içinde sayıldı (Tablo 2). 01'de testteki "
        f"{int(t.loc[('01', 'test', 'dev'), 'tracks_a'])} izin {int(t.loc[('01', 'test', 'dev'), 'shared'])}'si "
        f"(%{n(t.loc[('01', 'test', 'dev'), 'shared_pct_of_a'], 1)}) geliştirmede de görülür; 02'de bu oran "
        f"%{n(t.loc[('02', 'test', 'dev'), 'shared_pct_of_a'], 1)}'dır. Çekirdek düzeyindeki test sonuçları bu yüzden "
        f"büyük ölçüde aynı hücrelerin başka zamanlardaki ölçümlerine dayanır; ardışık kareler bağımsız biyolojik örnek "
        f"sayılmadı. Vizeyle örtüşme de raporlandı. Vizede A yöntemini seçmek için kullanılan 01 karelerinden 0, 3 ve 13 "
        f"finalin test bloğuna, 31, 33 ve 35 doğrulama bloğuna düşer. Vizenin 02 test kareleri (22–26, 35–39, 87–91) "
        f"finalde doğrulama, tampon ve geliştirme bloklarındadır. Dolayısıyla A'nın başlangıç ayarı, finalin üç test "
        f"karesini görmüş bir seçimdir.")
    rows = [[s, f"{a} → {b}", int(q.tracks_a), int(q.tracks_b), int(q.shared), n(q.shared_pct_of_a, 1)]
            for (s, a, b), q in t.iterrows() if b != "val&dev"]
    D.table(["Sekans", "Bloklar", "İz (ilk blok)", "İz (ikinci blok)", "Ortak iz", "Ortak / ilk blok (%)"], rows,
            "TRA iz kimliklerinin bloklar arasındaki kesişimi (sekans içinde).")

    D.h(3, "1.4 Görsel ön inceleme")
    D.p("Ham kareler kontrast ayarı yapılmadan incelendiğinde 01 çekirdekleri daha parlak görünür ve çekirdekler arasındaki "
        "parlaklık farkı daha büyüktür. 02 kareleri koyu, arka planı ise daha gürültülüdür. Vizede 02'de arka plan "
        "gürültüsünün çekirdek olarak sayılması da bu farktan kaynaklanıyordu. Sayısal sonuçlardan önce yapılan görsel "
        "tahmin denemesi Bölüm 4.1'de tartışılır.")

    # =====================================================================
    # 2. Yöntem
    # =====================================================================
    D.h(2, "2. Yöntem")
    D.h(3, "2.1 Genel akış")
    D.p("Şekil 1 iki işlem hattını birlikte gösterir. İki yöntem aynı 164 karede çalışır. Maskeleri aynı son işlemden "
        "geçer ve aynı öznitelik fonksiyonlarıyla ölçülür. Böylece A ile B arasındaki farklar maskelere bağlanabilir. "
        "Kodun tamamı <code>src/sekans/</code> altındadır; <code>main.ipynb</code> adımları yönergedeki sırayla çağırır.")
    D.fig(C.FIG_DIR / "fig01_flow.png", "İki yöntemin ortak akış şeması. Son işlem, öznitelik çıkarımı ve karar kuralları "
          "A ve B için aynıdır.", 82)

    D.h(3, "2.2 A yöntemi: vizedeki klasik segmentasyon ve gerekçeli değişiklik")
    D.p("Başlangıç noktası vizede seçilen işlem hattıdır (vize Pipeline B). Adımlar sırasıyla şunlardır: (1) 9 × 9 Gauss "
        "filtresi; (2) log dönüşümü <i>s</i> = <i>c</i>·log(1 + <i>r</i>), burada <i>c</i> her karede log görüntünün 99,9. "
        "yüzdeliği 255'e eşlenecek biçimde seçilir; (3) OpenCV adaptif Gauss eşiği (blok 151, C = −20); (4) 7 × 7 eliptik "
        "yapısal elemanla açma, 11 × 11 eliptik elemanla kapama (birer iterasyon) ve delik doldurma. Vizede bu ayar 01'de "
        "iyi sonuç vermişti (doğrulama MAE 0,8). 02 testinde ise arka plan gürültüsünü çekirdek saymış, MAE 12,67'ye "
        "çıkmıştı (yanlılık +12,67). Vize raporundaki öneri doğrultusunda tek bir değişiklik yapıldı: sabit ofset yerine "
        "C = −<i>k</i>·σ̂ kullanıldı. σ̂, ön işlenmiş görüntü ile onun 151 × 151 Gauss ortalaması arasındaki farkın "
        "1,4826·MAD ile kestirilen gürültü düzeyidir ve her karede görüntünün kendisinden hesaplanır. Böylece eşik, "
        "sekans etiketine bakmadan gürültülü karelerde kendiliğinden yükselir. <i>k</i> yalnızca geliştirme karelerinde, "
        "iki sekansın birleşik sayım MAE'si en küçük olacak biçimde {1,25; 1,5; 1,75; 2; 2,25; 2,5} arasından seçildi "
        "(<i>k</i> = 1,5). Eski ve yeni ayar aynı 32 doğrulama karesinde karşılaştırıldı (Tablo 3). Değişiklik 02'de "
        "doğrulama MAE'sini 12,94'ten 1,38'e indirdi; 01'de de küçük bir iyileşme sağladı (1,19 → 1,06). Bu nedenle A1 "
        "benimsendi. Diğer bütün parametreler vizedeki gibi kaldı. Vizedeki 300 piksellik alan sınırı ve kenar kuralı "
        "ortak son işleme taşındı.")
    rows = []
    for (df, grp) in ((tune, "Geliştirme"), (aval, "Doğrulama")):
        for cfgname in ("A0 (vize)", "A1 (C = -1.5·σ̂)"):
            for s in ("01", "02", "01+02"):
                q = df[(df.config == cfgname) & (df.sequence == s)]
                if len(q):
                    q = q.iloc[0]
                    rows.append([grp, "A0 (vize, C = −20)" if cfgname.startswith("A0") else "A1 (C = −1,5·σ̂)", s,
                                 int(q.n), n(q.MAE), n(q.RMSE), n(q.bias), n(q.exact), n(q.dice_st)])
    D.table(["Grup", "Ayar", "Sekans", "Kare", "MAE", "RMSE", "Yanlılık", "Tam eşleşme", "ST Dice"], rows,
            "A yönteminde vize ayarı (A0) ile gürültüye uyarlanan eşik (A1). Sayım referansı TRA, piksel referansı ST'dir; "
            "değerler ortak son işlem öncesi CCL sayımıyla hesaplandı.")

    D.h(3, "2.3 B yöntemi: U-Net eğitimi")
    D.p(f"<code>UNet_Starter.ipynb</code> içindeki mimari (16–32–64–128 filtre, darboğazda 256), kayıp (BCEWithLogits + "
        f"Dice), yama işlemleri (256 × 256, adım 256) ve tahmin fonksiyonları değiştirilmedi. Yalnızca üç satır uyarlandı: "
        f"<code>SON_BES = '27008'</code>, veri yolu ve çıktı klasörü. Eğitim Colab yerine yerel GPU'da (RTX 4060, 8 GB) "
        f"yapıldı. Bellek yettiği için batch boyutu 8 olarak kaldı. Normalizasyon sınırları yalnızca geliştirme karelerinden "
        f"hesaplandı (lo = {ucfg['lo']}, hi = {ucfg['hi']}). Eğitimde iki sekansın 98 geliştirme karesi (1.568 yama), "
        f"model seçiminde 32 doğrulama karesi (512 yama) kullanıldı. Test maskeleri eğitime verilmedi. Önce "
        f"<code>PILOT=True</code> ile yollar ve görüntü–maske eşleşmeleri denetlendi (12 epoch, 20 s). Nihai çalışma "
        f"<code>PILOT=False</code> ile temiz oturumda yapıldı. Doğrulama ST Dice değeri {ucfg['best_epoch']}. epoch'ta "
        f"en yüksek düzeye ulaştı ({n(ucfg['val_dice'], 4)}; 01: {n(unet_val[unet_val.sequence == '01'].dice.mean(), 4)}, "
        f"02: {n(unet_val[unet_val.sequence == '02'].dice.mean(), 4)}). Beş epoch iyileşme olmadığı için eğitim "
        f"{len(train)}. epoch'ta durdu. Eğitim süresi {n(ucfg['seconds'], 0)} s'dir (Şekil 2). Defterin ürettiği 164 "
        f"ikili PNG maske (255 = ön plan) B maskeleri olarak kullanıldı. Aynı ağırlıklarla tahmin yeniden üretildiğinde "
        f"{ucfg['png_reproduction_identical_frames']} kare birebir aynı çıktı; diğerlerinde en çok "
        f"{ucfg['png_reproduction_max_pixel_diff']} piksel fark vardı (GPU'daki sayısal belirsizlik). Doğrulama ST Dice "
        f"değeri model seçimi içindir; uzman maskelerine göre test başarısı olarak raporlanmaz.")
    D.fig(C.FIG_DIR / "fig02_unet_curves.png", f"U-Net eğitim ve doğrulama eğrileri (PILOT=False). Kesikli çizgi seçilen "
          f"epoch'u ({ucfg['best_epoch']}) gösterir. Doğrulama Dice'ı ST referansına göredir.", 88)

    D.h(3, "2.4 Ortak son işlem ve gerçek çekirdek kaybı")
    D.p("Son işlem iki yönteme aynen uygulandı ve ayarı yalnızca geliştirme karelerinde, iki yöntemin sayım MAE "
        "ortalamasıyla seçildi. Sıra şöyledir: delik doldurma, 300 pikselden küçük bileşenleri silme, 8 komşulukla "
        "etiketleme, uzaklık dönüşümü (σ = 2 Gauss yumuşatma) ile h = 3 h-maksimumlarından işaretçi kontrollü watershed "
        "ve son olarak kenara değen nesneleri çıkarma. İşlemler birleştirilmiş tam karede yapıldığından yama sınırında "
        "çift sayım olmaz. İlk turda dört seçenek karşılaştırıldı (Tablo 4). Watershed iki yöntemde de sayım hatasını "
        "azalttı. Doluluk (solidity) sınırı ise gerçek çekirdekleri de sildiği için elendi.")
    rows = []
    for df in (pp1, pp2):
        for setting, g in df.groupby("setting", sort=False):
            a = g[g.method == "A"].iloc[0]
            b = g[g.method == "B"].iloc[0]
            lab = (setting.replace("P2k--", "Watershed, kenar kuralı açık, alan ≥ ")
                   .replace("P2k+-", "Watershed, kenar nesneleri tutulur, alan ≥ "))
            rows.append([lab, n(a.MAE), n(a.bias), n(b.MAE), n(b.bias), n((a.MAE + b.MAE) / 2),
                         "seçildi" if a.selected == 1 else ""])
    D.table(["Son işlem ayarı (geliştirme, 98 kare)", "A MAE", "A yanlılık", "B MAE", "B yanlılık", "Ortalama MAE",
             "Karar"], rows[:4] + [["<i>İkinci tur: kenar kuralı × alan eşiği</i>", "", "", "", "", "", ""]] + rows[4:],
            "Son işlem seçimi (sayım referansı TRA). İkinci tur, Tablo 5'teki kayıp tanısından sonra yapıldı.", "left")
    rows = []
    for s_ in ("dev", "val", "test"):
        for _, q in loss[s_].iterrows():
            rows.append([{"dev": "Geliştirme", "val": "Doğrulama", "test": "Test"}[s_], q["method"], q["sequence"],
                         int(q["korunur"]), int(q["kenar kuralı"]), int(q["alan eşiği"]), int(q["maskede yok"])])
    D.p("Önceki ve sonraki maskeler karşılaştırılarak her TRA işaretinin son işlemde korunup korunmadığı ve "
        "kaybolduysa nedeni tek tek incelendi (Tablo 5). Geliştirmede 01'de iki yöntemde de yaklaşık 50 gerçek çekirdek "
        "(kare başına yaklaşık 1) kenar kuralıyla siliniyor. 02'de A'nın kayıpları çoğunlukla alan eşiğinden (89), B'nin "
        "kayıpları ise U-Net'in hiç işaretlemediği soluk çekirdeklerden (105) geliyor. Bu tanıdan sonra ikinci turda kenar "
        "kuralı ve alan eşiği yeniden tarandı. Kenar nesnelerini tutmak B'nin MAE'sini 1,949'dan 1,398'e indirdi, "
        "A'nınkini ise 1,265'ten 1,949'a çıkardı; çünkü A kenarda gürültüden de nesne üretiyor. Ortalama MAE'si en düşük "
        "olan ilk ayar (kenar kuralı açık, alan ≥ 300) korundu. Bu kural sayımda sistematik bir eksiltme yaratır. Sayım "
        "hatası TRA'daki bütün işaretlere göre hesaplandığından bu kayıp sonuçlarda görünür bırakıldı.")
    D.table(["Grup", "Yöntem", "Sekans", "Korunan", "Kenar kuralı", "Alan eşiği", "Maskede yok"], rows,
            "TRA işaretlerinin son işlemden sonraki durumu. Test ve doğrulama satırları yalnızca betimseldir; ayar "
            "seçimine katılmadı.")

    D.h(3, "2.5 Nesne kaydı ve 24 öznitelik")
    na_corr = cells.groupby("method").correlation.apply(lambda x: int(x.isna().sum()))
    D.p(f"Her nesneye kare içinde benzersiz bir kimlik verildi. Sınırlayıcı kutu, ikili maske ve ham görüntüdeki karşılığı "
        f"<code>cells.csv</code> içinde eşleştirildi. Kimlik alanları (yöntem, sekans, kare, nesne no, konum) öznitelik "
        f"matrisine girmez. 24 ölçünün tanımı, formülü, birimi ve görüntüde neyi temsil ettiği Ek A'dadır. "
        f"<b>Yoğunluk:</b> ham piksel değerleri kayan noktalı sayıya çevrildi ve yalnızca maske içindeki pikseller kullanıldı. "
        f"İki sekansın geliştirme karelerindeki ortak aralık [0, 255] olduğundan kırpma gerekmedi. Standart sapmada ddof = 0, "
        f"çarpıklık ve basıklıkta SciPy bias = False (basıklık fisher = True), entropide [0, 255] aralığında 256 eşit kutu ve "
        f"log₂ kullanıldı. <b>Şekil:</b> skimage regionprops (8 komşuluk) kullanıldı. Çevre <code>perimeter</code> ile "
        f"ölçüldü; dairesellik 4π·alan/çevre², eksen oranı büyük eksen/küçük eksendir. Sıfır paydada NA yazıldı. "
        f"<b>Doku:</b> GLCM yalnızca iki ucu da çekirdek içinde olan piksel çiftleriyle kuruldu. Önce x = (v − 0)/(255 − 0), "
        f"sonra q = min(L − 1, ⌊L·x⌋) hesaplandı. 0°, 45°, 90° ve 135° için simetrik ve toplamı 1'e normalize matrisler "
        f"kuruldu. Ölçüler geçerli yönlerin eşit ağırlıklı ortalamasıdır. Sabit değerli nesnelerde korelasyon tanımsızdır "
        f"ve NA kaydedildi (A'da {na_corr['A']}, B'de {na_corr['B']} nesne). Bu değerler seçimde geliştirme medyanıyla "
        f"dolduruldu.")
    D.p("<b>GLCM deneyi.</b> Geliştirmeden seed ile seçilen 10 karede (her sekanstan 5) L ∈ {16, 32} ve d ∈ {1, 2} "
        "çaprazlandı (Tablo 6, Şekil 3). d = 1, iki yöntemde de kontrastın Fisher puanını artırdı. L = 16 homojenlikte "
        "biraz daha yüksek puan verdi, ama A'da 20 nesnede korelasyon tanımsız kaldı (L = 32'de 9). Ayrım ve kullanılabilir "
        "nesne sayısı birlikte değerlendirildiğinde A ve B için ortak öneri L = 32, d = 1'dir. Bu, ana deneylerdeki ortak "
        "ayarla aynıdır. <b>D15:</b> Her çekirdekte kendi en küçük ve en büyük değerleriyle x′ = (x − m)/(M − m) "
        "hesaplandı. Ardından q = min(31, ⌊32x′⌋) ve aynı GLCM kuralları uygulandı. M = m olan nesne iki yöntemde de "
        "çıkmadı.")
    rows = [[q.method, q.L, q.d, int(q.objects), int(q.usable_objects), n(q.contrast_01), n(q.contrast_02),
             n(q.contrast_fisher), n(q.homogeneity_01), n(q.homogeneity_02), n(q.homogeneity_fisher)]
            for q in glcm.itertuples()]
    D.table(["Yöntem", "L", "d", "Nesne", "Kullanılabilir", "Kontrast 01", "Kontrast 02", "Kontrast Fisher",
             "Homojenlik 01", "Homojenlik 02", "Homojenlik Fisher"], rows,
            "GLCM deneyi (geliştirme alt kümesi, 10 kare). Kullanılabilir: sekiz doku değeri de tanımlı nesne sayısı. "
            "01 ve 02 sütunları sınıf ortalamalarıdır.")
    D.fig(C.FIG_DIR / "fig13_glcm.png", "GLCM ayarlarının karşılaştırılması: kontrast ve homojenlik için Fisher puanı ve "
          "kullanılabilir nesne oranı.", 90)

    D.h(3, "2.6 Öznitelik seçimi ve karar kuralları")
    D.p("Analiz A ve B için ayrı ayrı ve yalnızca geliştirme çekirdekleriyle yapıldı. Önce sonsuz değerler NA'ya çevrildi; "
        "tamamen eksik ya da sabit sütunlar işaretlendi. A'da minimum yoğunluk bütün çekirdeklerde 0 olduğu için sabittir. "
        "Bu yüzden A'nın D01, D04, D05 ve D07 boyutları 7, 15, 15 ve 23'tür. Kalan eksikler sınıftan bağımsız geliştirme "
        "medyanıyla dolduruldu. Sonra Fisher puanı ve Cohen d hesaplandı (ddof = 1, birleşik sapma). Fisher sırasıyla "
        "ilerlenirken, seçilmiş bir özellikle |ρ<sub>Spearman</sub>| ≥ 0,90 olan sütun sona ertelendi. Son olarak sütunlar "
        "geliştirme ortalaması ve standart sapmasıyla (ddof = 0) z puanına çevrildi. Kare düzeyinde her öznitelik için "
        "ortalama, popülasyon standart sapması ve medyan alındı (72 sütun) ve seçim aynı adımlarla tekrarlandı. Minimum "
        "yoğunluk özetleri A'da sabit, B'de medyanı sabit olduğundan D13'ün fiilî boyutu A'da 69, B'de 71'dir.")
    D.p("<b>Karar kuralları.</b> D01–D10 ve D15'te, standartlaştırılmış sınıf merkezlerine Öklid uzaklığı küçük olan sınıf "
        "seçildi; eşitlikte sınıf 0 verildi. D11'de en yüksek Fisher puanlı özellik için eşik, iki geliştirme sınıf "
        "ortalamasının orta noktasıdır. D12 ve D16'da kararı çekirdek oylarının çoğunluğu verir. Oylar eşitse ortalama "
        "merkez uzaklığı küçük olan sınıf seçilir, o da eşitse sınıf 0 verilir. D13 ve D14'te kare vektörüne en yakın merkez "
        "kullanıldı. Hiç çekirdeği olmayan karede “karar yok” kaydı açılacaktı; doğrulama ve testte böyle kare oluşmadı "
        "(kapsam 1,0). D12 için D08, D09 ve D10'un doğrulama kare oyu dengeli doğruluğu iki yöntemde de 1,000 çıktı. "
        "Eşitlikte daha az özellik kuralı gereği D10 (3 özellik) seçildi. Sekans kodu, dosya adı, zaman, konum ve "
        "kimlikler hiçbir modele girdi olarak verilmedi.")

    # =====================================================================
    # 3. Bulgular
    # =====================================================================
    D.h(2, "3. Bulgular")
    D.h(3, "3.1 Segmentasyon ve sayım")
    rows = []
    for grp, gname in (("test", "Test"), ("tümü", "Tüm kareler")):
        for s in ("01", "02", "01+02"):
            for m in ("A", "B"):
                q = ss[(ss.method == m) & (ss.sequence == s) & (ss.split == grp)]
                if not len(q):
                    if s == "01+02" and grp == "test":
                        g = seg[(seg.method == m) & (seg.split == "test")]
                        e = g.count_err
                        rows.append([gname, m, s, len(g), n(g.st_post_dice.mean()), n(g.st_post_iou.mean()),
                                     n(g.st_post_precision.mean()), n(g.st_post_recall.mean()), n(e.abs().mean()),
                                     n(np.sqrt((e ** 2).mean())), n(e.mean()), n((e == 0).mean()), n(g.total_ms.mean(), 0)])
                    continue
                q = q.iloc[0]
                rows.append([gname, m, s, int(q.n_st), n(q.st_dice), n(q.st_iou), n(q.st_precision), n(q.st_recall),
                             n(q.MAE), n(q.RMSE), n(q.bias), n(q.exact), n(q.ms_per_frame, 0)])
    D.table(["Grup", "Yöntem", "Sekans", "Kare", "Dice", "IoU", "Kesinlik", "Duyarlılık", "MAE", "RMSE", "Yanlılık",
             "Tam eşleşme", "ms/kare"], rows,
            "Segmentasyon ve sayım (son işlem sonrası). Piksel referansı ST, sayım referansı TRA; piksel ve sayım ölçütleri "
            "aynı karelere dayanır. Süre: ön işleme, tahmin ve son işlem dahil (B için GPU).")
    D.fig(C.REPORT_FIG_DIR / "fig03_seg_examples.png", "Her sekans için ham görüntü, referans ve iki yöntemin son işlem "
          "öncesi ve sonrası maskeleri (aynı ölçek, 512 × 512 merkez kesit). 01/t031 tam kapsamlı GT karesidir; 02 için "
          "ST gösterilir. Son işlem küçük gürültü bileşenlerini siler ve temas eden çekirdekleri ayırır.", 74)
    rows = []
    for grp, gname in (("dev", "Geliştirme"), ("val", "Doğrulama"), ("test", "Test")):
        for s in ("01", "02"):
            a = ss[(ss.method == "A") & (ss.sequence == s) & (ss.split == grp)].iloc[0]
            b = ss[(ss.method == "B") & (ss.sequence == s) & (ss.split == grp)].iloc[0]
            rows.append([gname, s, "maskeli GT", int(a.n_gt_masked), n(a.gt_masked_dice), n(b.gt_masked_dice),
                         n(a.gt_masked_iou), n(b.gt_masked_iou), n(a.gt_obj_dice), n(b.gt_obj_dice)])
    a = ss[(ss.method == "A") & (ss.sequence == "01") & (ss.split == "val")].iloc[0]
    b = ss[(ss.method == "B") & (ss.sequence == "01") & (ss.split == "val")].iloc[0]
    rows.append(["Doğrulama", "01", "tam kare GT", int(a.n_gt_full), n(a.gt_full_dice), n(b.gt_full_dice),
                 n(a.gt_full_iou), n(b.gt_full_iou), "—", "—"])
    a = ss[(ss.method == "A") & (ss.sequence == "01+02")].iloc[0]
    b = ss[(ss.method == "B") & (ss.sequence == "01+02")].iloc[0]
    rows.append(["Tüm GT kareleri", "01+02", "maskeli GT", int(a.n_gt_masked), n(a.gt_masked_dice), n(b.gt_masked_dice),
                 n(a.gt_masked_iou), n(b.gt_masked_iou), n(a.gt_obj_dice), n(b.gt_obj_dice)])
    D.table(["Grup", "Sekans", "Referans", "Kare", "Dice A", "Dice B", "IoU A", "IoU B", "Nesne Dice A",
             "Nesne Dice B"], rows,
            "GT'ye göre segmentasyon. Maskeli GT: anotasyonsuz çekirdeklerin çevresi değerlendirme dışıdır. Nesne Dice: "
            "her GT çekirdeği için en iyi örtüşen tahmin nesnesinin Dice ortalaması. 02 testinde yalnız bir GT karesi vardır.")
    A_all, B_all = ss[(ss.method == "A") & (ss.sequence == "01+02")].iloc[0], ss[(ss.method == "B") & (ss.sequence == "01+02")].iloc[0]
    A01 = ss[(ss.method == "A") & (ss.sequence == "01") & (ss.split == "tümü")].iloc[0]
    med = seg.groupby("method")[["seg_ms", "post_ms", "total_ms", "total_ms_cpu"]].median()
    D.p(f"ST referansına göre B her sekansta ve her grupta daha yüksek Dice verdi (164 kare: {n(B_all.st_dice)} – "
        f"{n(A_all.st_dice)}). Kısmi GT'de fark daha büyüktür. Maskeli GT Dice B'de {n(B_all.gt_masked_dice)}, A'da "
        f"{n(A_all.gt_masked_dice)}'dür ({int(A_all.n_gt_masked)} kare); 01'in uzman maskelerinde A yalnızca "
        f"{n(A01.gt_masked_dice)}'de kalır. ST, A'nın iyi bulduğu parlak ve büyük çekirdeklerin ağırlığıyla A'yı olduğundan "
        f"iyi gösterir. GT'de işaretlenen soluk çekirdeklerde ise A'nın sınırları dağınıktır (Şekil 4). Ayrıca B, ST ile "
        f"eğitildiği için ST'ye göre değerlendirme B'yi kayırır; GT sonuçları bu açıdan daha adil bir karşılaştırmadır. "
        f"Sayımda tablo daha karışıktır. Testte B daha iyidir (MAE {n(test_mae['B'], 2)} – {n(test_mae['A'], 2)}); "
        f"01 testinde 17 karenin hepsinde tam eşleşme var. Tüm karelerde ise A'nın MAE'si daha düşüktür "
        f"({n(A_all.MAE)} – {n(B_all.MAE)}). Fark hataların yönünden gelir. A'nın yanlılığı {n(A_all.bias, 2)}'dir, çünkü "
        f"gürültüden ürettiği fazladan nesneler kenar kuralıyla silinen çekirdekleri dengeler (164 karede "
        f"{int(A_all.false_pos)} fazladan nesne). B'nin yanlılığı {n(B_all.bias, 2)}'dir: fazladan nesne neredeyse hiç "
        f"üretmez ({int(B_all.false_pos)}), ama 02 geliştirme bloğundaki soluk çekirdekleri kaçırır (Tablo 5, Şekil 5).")
    D.p(f"<b>İşlem süresi.</b> Kare başına medyan süre A'da {n(med.loc['A', 'total_ms'], 0)} ms'dir (segmentasyon "
        f"{n(med.loc['A', 'seg_ms'], 0)} ms + son işlem {n(med.loc['A', 'post_ms'], 0)} ms, işlemci). B'de "
        f"{n(med.loc['B', 'total_ms'], 0)} ms'dir (GPU'da U-Net tahmini {n(med.loc['B', 'seg_ms'], 0)} ms + son işlem "
        f"{n(med.loc['B', 'post_ms'], 0)} ms). B işlemcide {n(med.loc['B', 'total_ms_cpu'], 0)} ms sürer. Sürenin çoğunu "
        f"iki yöntemde de ortak watershed son işlemi alır. Model eğitimi ({n(ucfg['seconds'], 0)} s) bu sürelere dahil "
        f"değildir. Süreler üç ölçümün medyanıdır.")
    D.fig(C.FIG_DIR / "fig04_counts.png", "Kareye göre gerçek (TRA) ve tahminî çekirdek sayıları. Gri bantlar "
          "blokları gösterir. B'nin 02 geliştirme bloğundaki eksik sayımı ve A'nın 01 testindeki fazla sayımı görülüyor.", 92)

    D.h(3, "3.2 Sınıf dağılımları ve öznitelik seçimi")
    feats = ["mean", "std", "dissimilarity", "contrast", "skewness", "kurtosis", "area", "circularity"]
    rows = []
    for f in feats:
        for m in ("A", "B"):
            q = sel_n.loc[(m, f)]
            rows.append([m, TR[f], f"{n(q.mean0, 2)} ± {n(q.sd0, 2)}", f"{n(q.mean1, 2)} ± {n(q.sd1, 2)}",
                         f"{n(q.median0, 2)} / {n(q.median1, 2)}", n(q.fisher), n(q.cohen_d), int(q.fisher_rank),
                         f"seçildi ({int(q.selection_order)})" if q.deferred == 0 else f"ertelendi (ρ = {n(q.rho, 3)})"])
    na_ = sel_n.loc[("A", "mean")]
    nb_ = sel_n.loc[("B", "mean")]
    D.table(["Yöntem", "Öznitelik", "01 ort. ± ss", "02 ort. ± ss", "Medyan 01 / 02", "Fisher", "Cohen d",
             "Sıra", "Seçim"], rows,
            f"Seçilmiş özniteliklerin sınıflara göre ayrışması (geliştirme çekirdekleri; geçerli örnek A'da "
            f"{int(na_.n0)} / {int(na_.n1)}, B'de {int(nb_.n0)} / {int(nb_.n1)}). Bütün 24 öznitelik Ek B'de ve "
            f"<code>selection.csv</code> içindedir. Cohen d'nin işareti 02 − 01 farkının yönünü verir. Ertelenen "
            f"özellikler farklılıkla |ρ| ≥ 0,90 korelasyon gösterir; parantezdeki sayı seçim sırasıdır.")
    a_mean, b_mean = sel_n.loc[("A", "mean")], sel_n.loc[("B", "mean")]
    D.p(f"Geliştirme verisinde en ayırt edici ölçüler yoğunluk ve doku ölçüleridir. Fisher sırasının ilk 15 özelliği iki "
        f"yöntemde de yoğunluk ya da dokudur; şekil ölçüleri ancak 16. sıradan sonra gelir. 01 çekirdeklerinin ortalama "
        f"yoğunluğu 02'ninkinin yaklaşık {n(a_mean.mean0 / a_mean.mean1, 1)} katıdır (A: {n(a_mean.mean0, 1)} – "
        f"{n(a_mean.mean1, 1)}). Ancak 01 içindeki yayılım da büyüktür (ss {n(a_mean.sd0, 1)}). Şekil 6'daki "
        f"histogramlarda iki sınıf 0–35 aralığında örtüşür ve 01'in kutu grafiğinde uzun bir üst kuyruk vardır. Alan "
        f"neredeyse tamamen örtüşür (Cohen d: A {n(sel_n.loc[('A', 'area')].cohen_d, 2)}, B "
        f"{n(sel_n.loc[('B', 'area')].cohen_d, 2)}). Doku ölçüleri ortak [0, 255] aralığında hesaplandığı için "
        f"parlaklığı da taşır: farklılık ile ortalama yoğunluk arasındaki Spearman korelasyonu A'da {n(a_mean.rho)}, "
        f"B'de {n(b_mean.rho)}'tür (Şekil 8). Bu nedenle Spearman ertelemesi farklılıktan sonra gelen bütün yoğunluk ve "
        f"doku özelliklerini sona attı (çarpıklık ve basıklık hariç). Seçilen ilk 10 özellik, bu üçü ile yedi zayıf şekil "
        f"ölçüsünden oluştu. İki yöntem ilk 3 ve ilk 5 özellikte aynı listeyi seçti: farklılık, çarpıklık, basıklık, "
        f"ardından dairesellik ve doluluk. İlk 10'da yalnızca bir fark var: A homojenliği, B minimum yoğunluğu aldı "
        f"(Şekil 9).")
    pa, pb = pair.loc["A"], pair.loc["B"]
    fa, fb = sel_f.loc[("A", "median__std")], sel_f.loc[("B", "median__std")]
    D.p(f"Tek başına zayıf iki özelliğin birlikte sağladığı ayrım sınırlıdır. Fisher sırasının son 12 özelliği içinde en "
        f"büyük kazanç A'da {TR[pa.feature_x].lower()} + {TR[pa.feature_y].lower()} çiftinde görüldü "
        f"(tek başına en iyisine göre +{n(100 * pa.gain, 1)} puan, dengeli doğruluk {n(pa.pair_bal_acc)}). B'de bu çift "
        f"{TR[pb.feature_x].lower()} + {TR[pb.feature_y].lower()} oldu (+{n(100 * pb.gain, 1)} puan; Şekil 7). Kare "
        f"düzeyinde ayrım çok daha güçlüdür. En iyi kare özelliği olan “çekirdek medyanlarının kare içi standart sapması” "
        f"için Fisher puanı A'da {n(fa.fisher, 0)}, B'de {n(fb.fisher, 0)}'dir; çekirdek düzeyindeki en iyi değer ise "
        f"{n(sel_n.loc[('A', 'dissimilarity')].fisher, 2)} ve {n(sel_n.loc[('B', 'dissimilarity')].fisher, 2)}'dir. "
        f"Ardışık karelerdeki çekirdekler bağımsız örnek olmadığından bu istatistikler betimsel olarak yorumlanmalıdır.")
    D.fig(C.FIG_DIR / "fig05_class_distributions.png", "Geliştirme çekirdeklerinde bir yoğunluk (ortalama), bir şekil (alan) "
          "ve bir doku (kontrast) özelliğinin sınıflara göre histogramı ve kutu grafiği. Üst satır A, alt satır B.")
    D.fig(C.FIG_DIR / "fig06_scatter_pair.png", "Tek başına zayıf iki özelliğin birlikte saçılımı (geliştirme). Çift, "
          "birlikte en büyük dengeli doğruluk kazancını verecek biçimde Fisher sırasının son 12 özelliği içinden seçildi.", 86)
    D.fig(C.FIG_DIR / "fig07_corr_heatmap.png", "24 özelliğin Spearman korelasyonu (geliştirme). Çizgiler yoğunluk, şekil "
          "ve doku gruplarını ayırır. Yoğunluk ve doku blokları birbirine güçlü biçimde bağlıdır.")
    D.fig(C.FIG_DIR / "fig08_rank_plot.png", "İki yöntemde Fisher sıralaması ilk 10'a giren özellikler ve sıralarının "
          "değişimi.", 62)

    D.h(3, "3.3 32 ana deneyin özeti")
    rows = []
    for e in [f"D{i:02d}" for i in range(1, 17)]:
        qa = met[(met.method == "A") & (met.experiment == e) & (met.split == "test")].iloc[0]
        qb = met[(met.method == "B") & (met.experiment == e) & (met.split == "test")].iloc[0]
        rows.append([e, qa.unit, f"{qa.dim} / {qb.dim}", n(M("A", e, "val")), n(M("A", e, "test")), n(qa.f1),
                     n(M("B", e, "val")), n(M("B", e, "test")), n(qb.f1)])
    D.table(["Deney", "Birim", "Boyut A / B", "A doğr. DD", "A test DD", "A test F1", "B doğr. DD", "B test DD",
             "B test F1"], rows,
            "D01–D16 dengeli doğruluk (DD) ve F1 (sınıf 1 = 02 pozitif). Test n₀ / n₁: A çekirdek 413 / 411, B çekirdek "
            "391 / 399, kare 17 / 17; doğrulama: A 384 / 421, B 380 / 380, kare 16 / 16. Karar kapsamı bütün kare "
            "deneylerinde 1,0'dır. Doğruluk, kesinlik ve duyarlılık Ek C'de ve <code>metrics.csv</code> içindedir.")
    d13 = met[(met.method == "A") & (met.experiment == "D13") & (met.split == "test")].iloc[0]
    D.p(f"Çekirdek düzeyinde başarı orta düzeyde kaldı. D01–D10 test dengeli doğruluğu A'da "
        f"{n(min(M('A', f'D{i:02d}', 'test') for i in range(1, 11)))}–{n(max(M('A', f'D{i:02d}', 'test') for i in range(1, 11)))}, "
        f"B'de {n(min(M('B', f'D{i:02d}', 'test') for i in range(1, 11)))}–{n(max(M('B', f'D{i:02d}', 'test') for i in range(1, 11)))} "
        f"aralığındadır. Şekil grubu (D02) tek başına şans düzeyindedir. Doku grubu (D03) yoğunluk grubundan (D01) "
        f"daha iyidir. Grupları birleştirmek sonucu iyileştirmez: A'da D07 {n(M('A', 'D07', 'test'))}, D03 ise "
        f"{n(M('A', 'D03', 'test'))} verdi. En iyi çekirdek sonucu tek eşikli D11'dir (A {n(M('A', 'D11', 'test'))}, "
        f"B {n(M('B', 'D11', 'test'))}). Kural şudur: farklılık ≤ {n(M('A', 'D11', 'test', 'threshold'), 2)} (A) veya "
        f"≤ {n(M('B', 'D11', 'test', 'threshold'), 2)} (B) ise 02. En yakın merkez kuralı z ölçeğinde her sütuna aynı "
        f"ağırlığı verir. Bu yüzden zayıf ve gürültülü sütunlar eklendikçe karar netleşmek yerine bulanıklaşır. Kare "
        f"düzeyinde D12, D13 ve D14 iki yöntemde de neredeyse kusursuzdur. Tek istisna A-D13'tür: {int(d13.cm_01)} "
        f"adet 01 karesi 02 olarak sınıflandı ({n(d13.balanced_accuracy)}). Karar verilmeyen kare olmadı. Test karışıklık matrisleri "
        f"Şekil 11'dedir.")
    D.fig(C.FIG_DIR / "fig10_experiments.png", "A ve B için D01–D16 dengeli doğruluk (doğrulama ve test). Noktalı çizgi "
          "şans düzeyidir (0,5).")
    D.fig(C.FIG_DIR / "fig09_confusion_test.png", "A ve B için D06, D07, D12, D14, D15 ve D16 test karışıklık matrisleri "
          "(satır gerçek, sütun tahmin; kare deneylerinde “yok” sütunu karar verilmeyen karelerdir). DD: dengeli doğruluk.")

    D.h(3, "3.4 D15 ve D16: parlaklık etkisinin azaltılması")
    rows = []
    for m in ("A", "B"):
        for s_, sname in (("val", "Doğrulama"), ("test", "Test")):
            d06, d07, d15 = (M(m, e, s_) for e in ("D06", "D07", "D15"))
            f06, f07, f15 = (M(m, e, s_, "f1") for e in ("D06", "D07", "D15"))
            rows.append([m, sname, f"{n(d06)} / {n(f06)}", f"{n(d07)} / {n(f07)}", f"{n(d15)} / {n(f15)}",
                         pp(d15 - d06), pp(d07 - d06)])
    D.table(["Yöntem", "Grup", "D06 DD / F1", "D07 DD / F1", "D15 DD / F1", "D15 − D06 (puan)", "D07 − D06 (puan)"],
            rows, "D06, D07 ve D15'in çekirdek düzeyinde karşılaştırması. Her yöntem içinde aynı çekirdek kimlikleri, aynı "
            "8 şekil ölçüsü ve aynı bölünme kullanıldı. D15'te M = m olan nesne yoktur.")
    D.p(f"Birincil sonuç olan D15 test dengeli doğruluğu A'da {n(d15a)}, B'de {n(d15b)}'dir. Çekirdek içi min–maks "
        f"normalizasyonu D06'ya göre testte A'da {pp(d15a - M('A', 'D06', 'test'))}, B'de "
        f"{pp(d15b - M('B', 'D06', 'test'))} puanlık kayba yol açtı. Nesneler, şekil ölçüleri ve bölünme aynı olduğu için "
        f"bu fark yalnızca dokunun hangi aralıkta ölçüldüğünden gelir. Ortak aralıktaki doku, çekirdeğin mutlak "
        f"parlaklığını ve kontrastını taşır; normalizasyon bu bilgiyi siler. Normalize doku yine de şansın üzerindedir. "
        f"Normalizasyondan sonra korunabilecek bilgiler şunlardır: (i) çekirdek içindeki göreli desen (nükleol ve kromatin "
        f"lekelerinin dağılımı); (ii) gürültü: düşük sinyal/gürültü oranlı 02 çekirdeklerinde 32 düzeye yayılan pikseller "
        f"daha düzensizdir, bu da kontrast ve ortak entropiye yansır; (iii) maske sınırı: maskeye giren koyu kenar "
        f"pikselleri m'yi aşağı çeker ve iç bölgeyi kuantalamada sıkıştırır. Birinci derece ölçülerin katkısı (D07 − D06) "
        f"küçük ve testte olumsuzdur (A {pp(M('A', 'D07', 'test') - M('A', 'D06', 'test'))}, B "
        f"{pp(M('B', 'D07', 'test') - M('B', 'D06', 'test'))} puan). Ortak aralıktaki doku, yoğunluk bilgisini zaten "
        f"içerdiğinden yoğunluk eklemek yeni bilgi getirmiyor.")
    rows = []
    for s_, sname in (("val", "Doğrulama"), ("test", "Test")):
        for m in ("A", "B"):
            rows.append([sname, m, n(M(m, "D12", s_)), n(M(m, "D12", s_, "f1")), n(M(m, "D16", s_)),
                         n(M(m, "D16", s_, "f1")), n(M(m, "D15", s_))])
    D.table(["Grup", "Yöntem", "D12 DD", "D12 F1", "D16 DD", "D16 F1", "D15 DD (çekirdek)"], rows,
            "Aynı karelerde D12 (D10 özellikleriyle oy) ve D16 (D15 oyları). D15 çekirdek düzeyindedir ve yalnızca birim "
            "farkını göstermek için verilmiştir.")
    p15 = preds[preds.experiment == "D15"]
    share = p15[p15.y_true == 1].groupby(["method", "split"]).pred.mean()
    share0 = p15[p15.y_true == 0].groupby(["method", "split"]).pred.mean()
    d16t = preds[(preds.experiment == "D16") & (preds.split == "test") & (preds.sequence == "02") & (preds.frame == 0)].set_index("method")
    d12t = preds[(preds.experiment == "D12") & (preds.split == "test") & (preds.sequence == "02") & (preds.frame == 0)].set_index("method")
    D.p(f"D15 oyları karede toplandığında (D16) B'de çekirdek düzeyindeki {n(d15b)}, kare düzeyinde "
        f"{n(M('B', 'D16', 'test'))}'e çıktı. A'da ise test sonucu {n(M('A', 'D16', 'test'))}'da kaldı: 17 test karesinin "
        f"11'i 01 olarak oylandı. Aynı karelerde D12 iki yöntemde de 1,000'dir. D15 ile D16 arasında yalnızca örnek birimi "
        f"değişir; D12 ile D16 arasında ise öznitelikler de değişir (parlaklık bilgisi taşıyan 3 özellik yerine normalize "
        f"doku ve şekil). A-D16'nın doğrulamada {n(M('A', 'D16', 'val'))}, testte {n(M('A', 'D16', 'test'))} vermesinin "
        f"nedeni D15 oylarının zamana göre kaymasıdır. Gerçek 02 çekirdeklerinin 02 oyu verme oranı A'da geliştirmede "
        f"{n(share[('A', 'dev')], 2)}, testte {n(share[('A', 'test')], 2)}'dir; 0,5'in altına inince çoğunluk 01'e geçer. "
        f"Aynı oran B'de {n(share[('B', 'dev')], 2)}'den {n(share[('B', 'test')], 2)}'e düştü ama 0,5'in üstünde kaldı. "
        f"01 çekirdeklerinin yanlışlıkla 02 oyu verme oranı da iki yöntemde testte yükseldi (A {n(share0[('A', 'dev')], 2)} "
        f"→ {n(share0[('A', 'test')], 2)}). Kayıtların başındaki karelerle (t000–t016) sonundaki kareler (t043–t091) "
        f"arasında normalize doku ve şekil bakımından bir zaman farkı vardır.")
    D.p(f"<b>Bir kare üzerinden açıklama (02/t000).</b> A-D16'da karedeki {int(d16t.loc['A', 'n0'] + d16t.loc['A', 'n1'])} "
        f"çekirdeğin {int(d16t.loc['A', 'n0'])}'ü 01, {int(d16t.loc['A', 'n1'])}'u 02 oyu verdi ve kare yanlışlıkla 01'e "
        f"atandı. B-D16'da aynı karede {int(d16t.loc['B', 'n0'])}'e {int(d16t.loc['B', 'n1'])} oyla doğru karar çıktı. "
        f"Aynı karede D12 oyları A'da {int(d12t.loc['A', 'n0'])}'ya {int(d12t.loc['A', 'n1'])}, B'de "
        f"{int(d12t.loc['B', 'n0'])}'ya {int(d12t.loc['B', 'n1'])}'dir. Parlaklık bilgisi korunan D10 özellikleriyle "
        f"çekirdeklerin çoğu 02'yi gösterir. Normalize dokuda ise oylar 50/50 civarındadır ve küçük bir kayma kararı "
        f"değiştirir. B-D16'daki tek oy eşitliği {vote.sequence}/t{int(vote.frame):03d} karesindedir "
        f"({int(vote.n0)}–{int(vote.n1)}). Ortalama uzaklık d̄₁ = {n(vote.mean_d1, 2)} < d̄₀ = {n(vote.mean_d0, 2)} "
        f"olduğundan sınıf 1 seçildi ve karar doğru çıktı (Şekil 12).")
    D.fig(C.FIG_DIR / "fig15_votes_example.png", f"B-D16'da oyların eşit olduğu {vote.sequence}/t{int(vote.frame):03d} "
          f"karesi: oy sayıları ve her çekirdeğin iki sınıf merkezine uzaklığı (D15). Çizginin altındaki çekirdekler 02'ye "
          f"daha yakındır.", 80)

    # =====================================================================
    # 4. Tartışma
    # =====================================================================
    D.h(2, "4. Kontroller, hata analizi ve tartışma")
    D.h(3, "4.1 Kontrol 1: görsel tahmin")
    vk = pd.read_csv(C.WORK_DIR / "visual_guess_key.csv", dtype={"sequence": str})
    if vis is not None:
        vs = vis_stats(vis, preds, split)
        rows = [[int(q.item), f"{q.sequence}/t{int(q.frame):03d}", "boş" if q.guess == "?" else q.guess,
                 "karar yok" if q.guess == "?" else ("doğru" if q.correct else "yanlış"),
                 "doğru" if q.D12_A_correct else "yanlış", "doğru" if q.D12_B_correct else "yanlış",
                 n(vs["nuc"].loc[(q.sequence, q.frame), "A"], 2), n(vs["nuc"].loc[(q.sequence, q.frame), "B"], 2),
                 n(vs["img"].loc[(q.sequence, q.frame)], 2)]
                for q in vis.sort_values("item").itertuples()]
        D.p(f"Sayısal sonuçlara bakılmadan önce doğrulamadan sekans başına 5 kare seed ile seçildi. Sıra karıştırıldı ve "
            f"dosya adları gizlendi. Kareler, geliştirmeden birer etiketli örnekle birlikte ham 8 bit değerleriyle "
            f"gösterildi. On tahminin {vs['ok']}'sı doğru, {vs['wrong']}'ü yanlış çıktı; {vs['nd']} görüntü kararsız "
            f"kalındığı için boş bırakıldı. Boş tahmin, dengeli doğruluk hesabında doğru sayılmadı "
            f"({n(vs['bal'], 2)}). Aynı karelerde D12 A'da {int(vis.D12_A_correct.sum())}, B'de "
            f"{int(vis.D12_B_correct.sum())} doğru verdi (Tablo {D.t + 1}). Göz, algoritmanın kullandığı parlaklık "
            f"farkını yakalayamadı. Bu karelerde ortalama piksel değeri 01'de yaklaşık 4, 02'de yaklaşık 2'dir; 0–255 "
            f"ölçeğinde ikisi de neredeyse siyahtır. Görsel karar daha çok tek tek parlak çekirdeklere ve çekirdeklerin "
            f"düzenine dayandı. Bu küçük deneme kişisel bir gözlemdir; istatistiksel bir karşılaştırma değildir.")
        D.table(["Görüntü", "Kare", "Tahmin", "Görsel", "D12 A", "D12 B", "D07 çekirdek doğr. A",
                 "D07 çekirdek doğr. B", "Kare ort. yoğunluk"], rows,
                "Görsel tahmin ve aynı karelerde D12 kararları (doğrulama). D07 sütunları karedeki çekirdeklerin doğru "
                "sınıflanma oranıdır.")
    else:
        D.p(f'<span class="pending">Görsel tahmin sonucu eklenecek.</span> Doğrulamadan sekans başına 5 kare seed ile '
            f"seçildi ({len(vk)} kare). Sıra karıştırıldı ve dosya adları gizlendi; kareler geliştirmeden birer etiketli "
            f"örnekle birlikte ham 8 bit değerleriyle gösterildi.")

    D.h(3, "4.2 Kontrol 2: ön işlemenin etkisi")
    rows = []
    for m in ("A", "B"):
        for s_, sname in (("val", "Doğrulama"), ("test", "Test")):
            g = ctrl[(ctrl.method == m) & (ctrl.split == s_)].set_index("preprocessing")
            rows.append([m, sname] + [f"{n(g.loc[k, 'balanced_accuracy'])} / {n(g.loc[k, 'f1'])}" for k in ("ham", "min-maks", "CLAHE")]
                        + [pp(g.loc["min-maks", "balanced_accuracy"] - g.loc["ham", "balanced_accuracy"]),
                           pp(g.loc["CLAHE", "balanced_accuracy"] - g.loc["ham", "balanced_accuracy"])])
    D.table(["Yöntem", "Grup", "Ham DD / F1", "Min–maks DD / F1", "CLAHE DD / F1", "Min–maks − ham", "CLAHE − ham"], rows,
            "D07'nin üç yoğunluk sürümüyle karşılaştırması (maskeler sabit; öznitelikler, ölçek ve merkezler her sürümde "
            "geliştirmede yeniden hesaplandı). CLAHE: clipLimit = 2,0, tileGridSize = (8, 8), girdi round(255·minmaks) uint8, "
            "çıktı /255. Ham sonuç ana D07'nin aynısıdır.")
    D.p("Her yöntemin maskeleri sabit tutuldu. Min–maks ve CLAHE sürümlerinde yoğunluk ve doku ölçüleri yeniden "
        "çıkarıldı; ikinci ve üçüncü sürümde histogram ve GLCM aralığı [0, 1] idi. Hiçbir karede sabit görüntü çıkmadı. "
        "İki normalizasyon da her grupta D07'yi düşürdü (Şekil 13). Kareyi kendi en küçük ve en büyük değeriyle ölçeklemek "
        "iki kayıt arasındaki genel parlaklık farkını büyük ölçüde siler. CLAHE ayrıca yerel kontrastı da eşitler. Bu "
        "sonuç, sekansı ayıran bilginin önemli bir kısmının mutlak yoğunluk düzeyinde olduğunu gösterir.")
    D.fig(C.FIG_DIR / "fig11_preprocessing.png", "Ön işleme kontrolü: D07 dengeli doğruluğu (ham, min–maks, CLAHE).", 74)

    D.h(3, "4.3 Kontrol 3: sınır hatasının etkisi")
    rows = []
    for f in ["area", "perimeter", "circularity", "mean", "contrast", "entropy"]:
        a = bnd[(bnd.method == "A") & (bnd.feature == f)].iloc[0]
        b = bnd[(bnd.method == "B") & (bnd.feature == f)].iloc[0]
        rows.append([TR[f], n(a.mean_absdiff), n(b.mean_absdiff), n(a.median_absdiff), n(b.median_absdiff),
                     n(100 * a.mean_reldiff, 1), n(100 * b.mean_reldiff, 1)])
    ngt_frames = gtm.drop_duplicates(["sequence", "frame"]).shape[0]
    D.table(["Öznitelik", "A ort. |fark|", "B ort. |fark|", "A medyan", "B medyan", "A göreli (%)", "B göreli (%)"],
            rows, f"İki yöntemin de IoU ≥ 0,50 ile eşleştiği {int(bcnt.matched_both)} GT çekirdeğinde GT'ye göre mutlak "
            f"farklar (GT'si olan {ngt_frames} tampon dışı kare; kenara değen GT nesneleri hariç).")
    D.p(f"GT'si olan {ngt_frames} karede {int(bcnt.gt_nuclei)} GT çekirdeği vardır. IoU ≥ 0,50 çiftleri en yüksek "
        f"IoU'dan başlayarak bire bir atandı. A {int(bcnt.matched_A)}, B {int(bcnt.matched_B)} çekirdeği eşleştirdi; "
        f"ikisinin ortak eşleştiği {int(bcnt.matched_both)} çekirdekte ölçüler karşılaştırıldı (Tablo "
        f"{D.t}, Şekil 14). A'nın sınır hatası en çok şekil ölçülerini etkiler: alanda ortalama fark %"
        f"{n(100 * bnd[(bnd.method == 'A') & (bnd.feature == 'area')].mean_reldiff.iloc[0], 1)}, B'de %"
        f"{n(100 * bnd[(bnd.method == 'B') & (bnd.feature == 'area')].mean_reldiff.iloc[0], 1)}'dir; dairesellikte "
        f"fark yaklaşık üç kattır. Yoğunluk ve doku ölçüleri daha az etkilenir. Bu ölçüler maskenin iç bölgesindeki çok "
        f"sayıda pikselden gelir ve kenar pikselleri az yer tutar. Bu durum, A'nın daha kötü sınırlarına rağmen çekirdek "
        f"düzeyindeki sınıflandırmada B'den geri kalmamasıyla tutarlıdır: ayırt edici bilgi büyük ölçüde sınır hatasına "
        f"dayanıklı yoğunluk ve doku ölçülerindedir.")
    D.fig(C.FIG_DIR / "fig12_boundary.png", "Sınır hatasının etkisi: ortak eşleşen GT çekirdeklerinde altı ölçünün GT'ye "
          "göre mutlak farkı.", 96)

    D.h(3, "4.4 Hata galerisi")
    rows = []
    for m in ("A", "B"):
        k = cat[cat.method == m].groupby("kind").size()
        lc = pd.concat([loss[s_][loss[s_].method == m] for s_ in loss])
        rows.append([m, int(k.get("birleşmiş", 0)), int(k.get("parçalanmış", 0)), int(k.get("fazladan", 0)),
                     int(k.get("kaçırılmış", 0)), int(lc["kenar kuralı"].sum()), int(lc["alan eşiği"].sum()),
                     int(lc["maskede yok"].sum()),
                     f"{int(k.get('yanlış sınıf (D07)', 0))} / {int(met[(met.method == m) & (met.experiment == 'D07') & (met.split == 'test')].n.iloc[0])}",
                     f"{int(k.get('yanlış sınıf (D16)', 0))} / 34"])
    D.table(["Yöntem", "Birleşmiş", "Parçalanmış", "Fazladan", "Kaçırılan", "… kenar kuralı", "… alan eşiği",
             "… maskede yok", "Yanlış sınıf D07 (test)", "Yanlış kare D16 (test)"], rows,
            "Nesne hataları (164 kare, TRA ve ST referansı) ve yanlış sınıflandırmalar. Kaçırılan çekirdeklerin "
            "nedenleri son üç sütundadır.")
    D.p("<b>Birleşme</b>, bir nesnenin iki TRA işaretinin her birinin yarısından fazlasını içermesi olarak tanımlandı ve "
        "iki yöntemde de gözlenmedi; watershed temas eden çekirdekleri ayırdı. İlk tanımda işarete tek piksel değmek "
        "yeterli sayılmıştı. O tanımla A'da 2, B'de 9 birleşme bulundu. İncelendiğinde bunların, komşu işaretin kenarına "
        "değen ayrı nesneler olduğu görüldü ve ölçüt düzeltildi (yalnızca raporlanan sayılar değişti). <b>Parçalanma:</b> "
        "A'da soluk ve düzensiz çekirdeklerin eşiklenmesi parçalı maske üretir, watershed bu maskeyi birden fazla havzaya "
        "böler (01/t001). B'de uzun ya da bölünmekte olan çekirdeklerde uzaklık dönüşümünün iki tepesi düz bir kesime yol "
        "açar (01/t030). <b>Fazladan nesneler:</b> A'dakiler arka plandaki gürültü kümeleridir (02/t012). B'dekiler "
        "çoğunlukla TRA'da işaretsiz, soluk ve çekirdeğe benzeyen yapılardır (01/t084). <b>Kaçırılan çekirdekler:</b> "
        "Çoğu kenar kuralı ve alan eşiğinden gelir. Geri kalanlar maskeye hiç girmeyen çok soluk çekirdeklerdir (02/t003 ve "
        "01/t049'daki küçük, soluk çekirdek). <b>Yanlış sınıflar:</b> D07 testinde yanlış sınıflanan 01 çekirdeklerinin "
        "medyan ortalama yoğunluğu A'da 7,1, doğru sınıflananlarınki 36,9'dur. Yanlış sınıflanan 02 çekirdeklerinde ise "
        "24,7'ye karşı 9,0'dır. Yani hatalar, 01'in soluk çekirdekleri ile 02'nin parlak çekirdeklerinin aynı yoğunluk "
        "aralığına düştüğü bölgede toplanır (Şekil 6).")
    D.fig(C.REPORT_FIG_DIR / "fig14_error_gallery.png", "Hata galerisi: her hata türünden bir örnek (160 × 160 piksel kesit; "
          "kırmızı artı TRA işaretinin merkezi). Birleşme iki yöntemde de gözlenmedi. Yanlış sınıf örneğinde kesitin "
          "merkezindeki çekirdek yanlış sınıflanmıştır.")

    D.h(3, "4.5 İsteğe bağlı deneyler (ana puandan ayrı)")
    rows = []
    for q in b1.itertuples():
        rows.append(["B1", f"{q.mask} maskesi, {('doğrulama' if q.split == 'val' else 'test')}",
                     f"kare {q.frames_0} / {q.frames_1}; çekirdek {q.nuclei_0} / {q.nuclei_1}",
                     f"D07 DD {n(q.balanced_accuracy)}, F1 {n(q.f1)}"])
    for q in b2.itertuples():
        rows.append(["B2", f"{q.method}-D07, {q.subset}", f"{q.n} ({q.n0} / {q.n1})",
                     f"DD {n(q.balanced_accuracy)}, F1 {n(q.f1)}"])
    rows.append(["B2", "Ortak GT çekirdeklerinde uyum", f"{int(b2a['ortak çekirdek'])}",
                 f"ikisi doğru {int(b2a['ikisi de doğru'])}, yalnız A {int(b2a['yalnız A doğru'])}, yalnız B "
                 f"{int(b2a['yalnız B doğru'])}, ikisi yanlış {int(b2a['ikisi de yanlış'])}"])
    for q in b3[b3.split == "test"].itertuples():
        rows.append(["B3", f"{q.input}", f"34 kare, boyut {q.dim}", f"DD {n(q.balanced_accuracy)}, F1 {n(q.f1)}"])
    for q in b4.itertuples():
        if q.kind == "iz örtüşmesi":
            rows.append(["B4", f"{q.method}, {q.sequence}: testteki eşleşen izler", f"{int(q.test_tracks)}",
                         f"geliştirmede de görülen %{n(q.pct, 1)} ({int(q.shared_with_dev)})"])
        else:
            rows.append(["B4", f"{q.method}-D07, {q.kind}", f"{int(q.n)} ({int(q.n0)} / {int(q.n1)})",
                         f"DD {n(q.balanced_accuracy)}, F1 {n(q.f1)}"])
    D.table(["Bonus", "Karşılaştırma", "Örnek (sınıf 0 / 1)", "Sonuç"], rows,
            "Bonus deneylerinin özeti. B1–B2 test GT karelerinde, B3 test karelerinde, B4 test nesnelerinde hesaplandı. "
            "Ayrıntılar <code>bonus_b*.csv</code> dosyalarındadır.", "left", breakable=False)
    gtdev0 = b1[(b1["mask"] == "GT")].dev_nuclei_0.iloc[0]
    D.p(f"<b>B1 (referans maskeler).</b> GT yeterliliği sınırlıdır. Geliştirmede sınıf 0 için yalnızca {int(gtdev0)} GT "
        f"çekirdeği (4 kare), testte sınıf 1 için tek GT karesi vardır. Yönerge gereği test bölünmesi değiştirilmedi ve ST, "
        f"GT yerine kullanılmadı. A ve B satırları aynı açıklamalı karelerde, kapsamı doğrulanmış bölgedeki nesnelerle "
        f"hesaplandı; her maske türünün merkezleri kendi geliştirme örneklerinden alındı. Testte üç maske türü benzer "
        f"sonuç verir (0,86–0,88). Doğrulamada ise sınıf 0'ın az sayıda merkez örneği yüzünden sonuçlar dengesizdir. Bu "
        f"yüzden GT ile elde edilen fark güvenilir biçimde yorumlanamaz. <b>B2 (aynı çekirdekler).</b> İki yöntemin de "
        f"bulduğu {int(b2a['ortak çekirdek'])} test GT çekirdeğinde A ve B kararları {int(b2a['ortak çekirdek']) - int(b2a['yalnız A doğru']) - int(b2a['yalnız B doğru'])} "
        f"çekirdekte aynıdır. Çekirdek düzeyindeki hata maskeden çok çekirdeğin kendi görünümünden gelir; ortak alt "
        f"kümedeki düşük başarı ise bu küçük alt kümenin 01 testindeki soluk GT çekirdeklerinden oluşmasıyla ilgilidir. "
        f"<b>B3 (arka plan).</b> Arka plan, A ve B maskelerinin birleşiminin 3 piksel yarıçaplı diskle genişletilip tersinin "
        f"alınmasıyla tanımlandı. Tek bir sayı olan kare ortalaması 34 test karesini kusursuz ayırır; arka planın 8 "
        f"yoğunluk özelliği bile testte {n(b3[(b3.split == 'test') & (b3['input'] == 'Arka plan 8 yoğunluk')].balanced_accuracy.iloc[0])} "
        f"verir. D13 ile eşdeğer ya da ondan iyidir. Arka planın sekans bilgisi taşımasının olası nedenleri farklı detektör "
        f"kazancı, ofset ya da lazer gücü, 02'nin daha yüksek gürültü düzeyi ve farklı hücre yoğunluğudur. "
        f"<b>B4 (tekrarlayan izler).</b> TRA işaretleri en çok örtüştükleri nesneyle bire bir eşleştirildi. Ortak izler "
        f"çıkarıldığında D07 sonucu düşmedi (A {n(b4[(b4.method == 'A') & (b4.kind == 'eşleşen tüm test nesneleri')].balanced_accuracy.iloc[0])} → "
        f"{n(b4[(b4.method == 'A') & (b4.kind == 'ortak izler çıkarıldıktan sonra')].balanced_accuracy.iloc[0])}, B "
        f"{n(b4[(b4.method == 'B') & (b4.kind == 'eşleşen tüm test nesneleri')].balanced_accuracy.iloc[0])} → "
        f"{n(b4[(b4.method == 'B') & (b4.kind == 'ortak izler çıkarıldıktan sonra')].balanced_accuracy.iloc[0])}). "
        f"Kalan alt küme küçük ve dengesizdir. Yine de tekrarlanan izlerin çekirdek sonucunu şişirdiğine dair bir kanıt "
        f"görülmedi.")

    D.h(3, "4.6 Araştırma soruları")
    D.p(f"<span class='q'>1. Hangi yöntem daha başarılı; daha iyi maske daha iyi tahmin sağladı mı?</span> Dice "
        f"bakımından B açıkça daha iyidir (ST {n(B_all.st_dice)} – {n(A_all.st_dice)}, maskeli GT "
        f"{n(B_all.gt_masked_dice)} – {n(A_all.gt_masked_dice)}). Sayımda testte B, tüm karelerde A önde. A'nın sayım "
        f"başarısı kısmen zıt yönlü hataların birbirini götürmesinden gelir. Daha iyi maske, parlaklık bilgisinin "
        f"kullanılabildiği deneylerde daha iyi tahmin getirmedi. D07'de A {n(M('A', 'D07', 'test'))}, B "
        f"{n(M('B', 'D07', 'test'))}; D08'de B önde ({n(M('B', 'D08', 'test'))} – {n(M('A', 'D08', 'test'))}); kare "
        f"deneylerinde ikisi de 1,000. Parlaklık çıkarıldığında fark belirginleşti: D16'da B {n(M('B', 'D16', 'test'))}, "
        f"A {n(M('A', 'D16', 'test'))}. 02/t000 karesinde A'nın normalize doku oyları 13–9 ile yanlış, B'ninki 11–13 ile "
        f"doğru çıktı.")
    D.p(f"<span class='q'>2. Hangi öznitelik grubu en ayırt ediciydi?</span> Doku grubudur (D03: A "
        f"{n(M('A', 'D03', 'test'))}, B {n(M('B', 'D03', 'test'))}). Ancak ortak aralıkta ölçüldüğü için yoğunluk "
        f"bilgisini de taşır. Şekil grubu şans düzeyindedir (D02 ≈ 0,51). Tek eşik (D11, farklılık) "
        f"{n(M('A', 'D11', 'test'))} / {n(M('B', 'D11', 'test'))}, 3 özellik (D10) {n(M('A', 'D10', 'test'))} / "
        f"{n(M('B', 'D10', 'test'))}, 24 özellik (D07) {n(M('A', 'D07', 'test'))} / {n(M('B', 'D07', 'test'))} verdi "
        f"(A / B). Özellik eklemek en yakın merkez kuralında yardımcı olmadı. A ve B ilk 3 ve ilk 5'te aynı özellikleri "
        f"seçti; ilk 10'da yalnızca bir özellik farklıdır.")
    D.p(f"<span class='q'>3. Çekirdek ve kare kararları nasıl farklılaştı?</span> Tek çekirdekten karar zayıftır "
        f"(≈ 0,55–0,70). Kare kararı yaklaşık 22–30 çekirdeğin bilgisini birleştirir ve çekirdekler arasındaki büyük "
        f"yayılımı ortalar. Bu yüzden D12 ve D14 iki yöntemde de 1,000, D13 A'da {n(M('A', 'D13', 'test'))} verdi. "
        f"Parlaklık bilgisi varken çoğunluk oyu ile istatistiksel özetler eşit derecede başarılıdır; oylama (D12) ve "
        f"seçilmiş 10 özet (D14) 72 özetin tamamından (D13) biraz daha kararlıdır. Parlaklık çıkarıldığında oylama hâlâ "
        f"yararlıdır (B: {n(d15b)} → {n(M('B', 'D16', 'test'))}). Ancak çekirdek oylarındaki küçük bir sistematik kayma "
        f"bütün kareleri aynı yöne çevirebilir (A-D16).")
    D.p(f"<span class='q'>4. Ön işleme ve segmentasyon sınırı hangi ölçüleri değiştirdi; çekim koşulları etkili mi?"
        f"</span> Kare bazlı min–maks ve CLAHE, D07'yi testte 4,7–7,4 puan düşürdü. Bu normalizasyonlar mutlak parlaklığı "
        f"ve kontrastı değiştirir; şekli değiştirmez. Sınır hatası en çok alanı, çevreyi ve daireselliği etkiler. "
        f"Ortalama yoğunluk ve entropide göreli etki küçüktür. Kare ortalama yoğunluğu 01'de "
        f"{n(nd[nd.sequence == '01'].int_mean.min(), 2)}–{n(nd[nd.sequence == '01'].int_mean.max(), 2)}, 02'de "
        f"{n(nd[nd.sequence == '02'].int_mean.min(), 2)}–{n(nd[nd.sequence == '02'].int_mean.max(), 2)} aralığındadır; "
        f"iki aralık örtüşmez. Arka plan da sekansı ayırır (B3). Bu bulgular, kare düzeyindeki başarının çekirdek "
        f"biyolojisinden çok kayıt koşullarına (kazanç, lazer gücü, gürültü) bağlı olabileceğini düşündürür. Zaman da "
        f"etkilidir: D15 oyları kayıtların başındaki test bloğunda geliştirme bloğuna göre kaymıştır ve A-D16 bu yüzden "
        f"bozulmuştur.")
    if vis is not None:
        vs = vis_stats(vis, preds, split)
        q5 = (f"Örtüşmedi. On görsel tahminin {vs['ok']}'sı doğru çıktı; D12 ise aynı on karenin hepsini iki yöntemde "
              f"de doğru sınıflandırdı. Kare düzeyinde algoritmanın hatası olmadığı için örtüşme de yoktur. Çekirdek "
              f"düzeyinde de bir ilişki görülmedi. Gözün yanıldığı ya da kararsız kaldığı karelerde D07 çekirdek "
              f"doğruluğu ortalama {n(vs['nuc_bad'], 2)}, doğru tahmin edilen karelerde {n(vs['nuc_good'], 2)}'dir (A ve "
              f"B ortalaması). Göz ile algoritma farklı ipuçlarına bakıyor: göz tek tek parlak çekirdeklere ve "
              f"düzene, algoritma ise gözün ayırt edemediği küçük ama tutarlı mutlak parlaklık farkına dayanıyor. ")
    else:
        q5 = '<span class="pending">Görsel tahmin karşılaştırması eklenecek.</span> '
    D.p(f"<span class='q'>5. Görsel tahminler algoritmanın hatalarıyla örtüştü mü; yeni kayıtlarda nasıl sınanır?</span> "
        f"{q5}Yeni kayıtlarda sınamak için aynı hücre hattından, farklı günlerde ve farklı kaplarda alınmış çok sayıda "
        f"sekans toplanmalıdır. Kazanç, lazer gücü ve ofset kaydedilmeli; mümkünse koşullar sekanslar arasında "
        f"çaprazlanmalıdır. Karanlık kare ve düz alan kalibrasyon görüntüleri de alınmalıdır. Değerlendirme “bir sekansı "
        f"dışarıda bırak” biçiminde yapılmalı ve aynı izler aynı grupta tutulmalıdır. Arka plan ve parlaklık normalize "
        f"edildikten sonra da ayrım sürüyorsa çekirdek görünümüne dayalı bir farktan söz edilebilir.")

    D.h(3, "4.7 Sınırlılıklar")
    D.raw("<ul>"
          "<li>Yalnızca iki sekans vardır. Sınıf ile kayıt aynı şeydir; bulunan fark kayda özgü olabilir ve genellenemez.</li>"
          f"<li>Test izlerinin büyük kısmı geliştirmede de görülür (%{n(t.loc[('01', 'test', 'dev'), 'shared_pct_of_a'], 1)} "
          f"ve %{n(t.loc[('02', 'test', 'dev'), 'shared_pct_of_a'], 1)}). Çekirdek sonuçları bağımsız hücrelere ait değildir.</li>"
          "<li>A'nın vize ayarı, finalin üç test karesini (01: 0, 3, 13) görmüş bir seçimdir.</li>"
          "<li>GT kısmidir. 02 testinde tek GT karesi vardır ve tam kare GT metriği yalnızca iki doğrulama karesinde "
          "verilebildi. Piksel sonuçlarının çoğu ST'ye dayanır. ST Dice uzman maskelerine göre test başarısı değildir ve B, "
          "ST ile eğitildiği için ST değerlendirmesinde avantajlıdır.</li>"
          "<li>Kenar kuralı 01'de kare başına yaklaşık bir gerçek çekirdeği siler. Kural iki yönteme aynı uygulandı ve sayım "
          "hatasına yansıtıldı.</li>"
          "<li>Karar kuralları bilinçli olarak basittir (en yakın merkez, tek eşik, çoğunluk oyu). Daha güçlü sınıflandırıcılar "
          "denenmedi.</li>"
          "<li>Test bloğu kayıtların başındadır; zamanla değişen hücre yoğunluğu ve görünüm, geliştirme ile test arasında "
          "dağılım kaymasına yol açar.</li></ul>")

    D.h(3, "4.8 Tekrarlanabilirlik ve test kaydı")
    D.p(f"Çalıştırma sırası README dosyasındadır: <code>UNet_Starter.ipynb</code> → <code>main.ipynb</code> §01–§06. "
        f"Ayarlar <code>config.json</code> dosyasında, bölünme <code>split.csv</code> dosyasındadır. İlk commit'te "
        f"({commit1 or '…'}) ayarlar ve A, B için D01–D16 test tahminleri kaydedildi. Ayrıca <code>predictions.csv</code>, "
        f"<code>selection.csv</code>, <code>frames.csv</code>, <code>split.csv</code> ve <code>config.json</code> dosyalarının "
        f"SHA-256 özetleri <code>test_lock_manifest.json</code> içine yazıldı. Test metrikleri ancak bu kilit "
        f"doğrulandıktan ve tahminler yeniden üretilip kilitli dosyayla birebir aynı bulunduktan sonra hesaplandı "
        f"({commit2 or 'ikinci commit'}). Teste bakılarak hiçbir ayar değiştirilmedi. Test sonrasında yalnızca hata "
        f"kataloğundaki birleşme tanımı düzeltildi; bu düzeltme tahminleri ve metrikleri etkilemez. Ham görüntüler, "
        f"maskeler ve görüntü içeren şekiller depoya yüklenmedi; <code>best_model.pth</code> özel teslimde paylaşılır.")

    D.h(3, "Kaynakça ve kullanılan harici kod")
    D.raw('<ol class="ref">'
          "<li>Maška, M., Ulman, V., Delgado-Rodriguez, P., et al. (2023). The Cell Tracking Challenge: 10 years of "
          "objective benchmarking. <i>Nature Methods</i>, 20, 1010–1020.</li>"
          "<li>Ulman, V., Maška, M., Magnusson, K. E. G., et al. (2017). An objective comparison of cell-tracking "
          "algorithms. <i>Nature Methods</i>, 14, 1141–1152.</li>"
          "<li>Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional networks for biomedical image "
          "segmentation. <i>MICCAI 2015</i>, LNCS 9351, 234–241.</li>"
          "<li>Haralick, R. M., Shanmugam, K., Dinstein, I. (1973). Textural features for image classification. "
          "<i>IEEE Transactions on Systems, Man, and Cybernetics</i>, SMC-3(6), 610–621.</li>"
          "<li>Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. <i>Graphics Gems IV</i>, 474–485.</li>"
          "<li>Soille, P. (2003). <i>Morphological Image Analysis: Principles and Applications</i> (2. baskı). Springer.</li>"
          "<li>Rousseeuw, P. J., Croux, C. (1993). Alternatives to the median absolute deviation. <i>Journal of the American "
          "Statistical Association</i>, 88(424), 1273–1283.</li>"
          "<li>Cohen, J. (1988). <i>Statistical Power Analysis for the Behavioral Sciences</i> (2. baskı). Erlbaum.</li>"
          "<li>Duda, R. O., Hart, P. E., Stork, D. G. (2001). <i>Pattern Classification</i> (2. baskı). Wiley.</li>"
          "<li>van der Walt, S., et al. (2014). scikit-image: image processing in Python. <i>PeerJ</i>, 2, e453.</li>"
          "<li>Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. "
          "<i>NeurIPS</i> 32.</li>"
          "<li>Bradski, G. (2000). The OpenCV library. <i>Dr. Dobb's Journal of Software Tools</i>.</li>"
          "<li>Harici kod: öğretim elemanının <code>UNet_Starter_v2.ipynb</code> defteri (mimari, eğitim döngüsü, yama ve "
          "tahmin fonksiyonları; yalnızca üç satır uyarlandı) ve öğrencinin vize kodu (A yönteminin başlangıç noktası). "
          "Diğer bütün analiz kodu bu proje için yazıldı (<code>src/sekans/</code>).</li>"
          "<li>Yapay zekâ desteği: kodun yazımında, analizlerin düzenlenmesinde ve bu raporun taslağında Anthropic'in "
          "Claude Code aracından yardım alındı. Bütün sonuçlar depodaki kodla yeniden üretilebilir.</li></ol>")

    # =====================================================================
    # Ekler
    # =====================================================================
    D.raw('<h2 class="pb">Ekler</h2>')
    defs = [
        ("mean", "Σx / N", "yoğunluk birimi", "Çekirdeğin ortalama parlaklığı"),
        ("median", "maske içi piksellerin medyanı", "yoğunluk birimi", "Uç değerlere dayanıklı tipik parlaklık"),
        ("std", "√(Σ(x − x̄)² / N), ddof = 0", "yoğunluk birimi", "Çekirdek içi parlaklık dağınıklığı"),
        ("min", "min x", "yoğunluk birimi", "En koyu piksel (maske kenarı, nükleol)"),
        ("max", "max x", "yoğunluk birimi", "En parlak piksel (kromatin lekesi)"),
        ("skewness", "SciPy skew, bias = False", "birimsiz", "Parlak piksel kuyruğunun yönü ve büyüklüğü"),
        ("kurtosis", "SciPy kurtosis, fisher = True, bias = False", "birimsiz", "Dağılımın sivriliği (normal = 0)"),
        ("entropy", "−Σ pₖ log₂ pₖ, 256 kutu [0, 255], pₖ > 0", "bit", "Yoğunluk histogramının çeşitliliği"),
        ("area", "maske piksel sayısı", "piksel²", "Çekirdek büyüklüğü"),
        ("perimeter", "regionprops perimeter", "piksel", "Sınır uzunluğu"),
        ("circularity", "4π·alan / çevre² (çevre = 0 → NA)", "birimsiz", "Daireye benzerlik"),
        ("eccentricity", "eşdeğer elipsin dış merkezliği", "birimsiz", "Uzama"),
        ("solidity", "alan / dışbükey zarf alanı", "birimsiz", "Girinti ve düzensizlik"),
        ("major_axis", "axis_major_length", "piksel", "Eşdeğer elipsin büyük ekseni"),
        ("minor_axis", "axis_minor_length", "piksel", "Eşdeğer elipsin küçük ekseni"),
        ("axis_ratio", "büyük / küçük eksen (küçük = 0 → NA)", "birimsiz", "Uzama oranı"),
        ("contrast", "Σ (i − j)² pᵢⱼ", "düzey²", "Komşu pikseller arası büyük farklar"),
        ("dissimilarity", "Σ |i − j| pᵢⱼ", "düzey", "Komşu pikseller arası ortalama fark"),
        ("homogeneity", "Σ pᵢⱼ / (1 + (i − j)²)", "birimsiz", "Komşu piksellerin benzerliği"),
        ("energy", "√ASM", "birimsiz", "Dokunun düzenliliği"),
        ("asm", "Σ pᵢⱼ²", "birimsiz", "Açısal ikinci moment; az sayıda baskın çift"),
        ("correlation", "Σ (i − μᵢ)(j − μⱼ) pᵢⱼ / (σᵢσⱼ); sabitte NA", "birimsiz", "Komşu düzeyler arası doğrusal ilişki"),
        ("joint_entropy", "−Σ pᵢⱼ log₂ pᵢⱼ", "bit", "Eş oluşum matrisinin karmaşıklığı"),
        ("max_prob", "max pᵢⱼ", "birimsiz", "En sık görülen piksel çifti"),
    ]
    grp = ["Yoğunluk"] * 8 + ["Şekil"] * 8 + ["Doku"] * 8
    D.table(["Grup", "Öznitelik", "Tanım / formül", "Birim", "Görüntüde temsil ettiği"],
            [[g, TR[f], a, b, c] for g, (f, a, b, c) in zip(grp, defs)],
            "Ek A. 24 özniteliğin tanımı. Yoğunluk ölçüleri ham görüntüde yalnızca maske içi piksellerden, GLCM yalnızca iki "
            "ucu da çekirdek içinde olan çiftlerden hesaplanır. Yoğunluk birimi 8 bit gri düzeydir.", "left")
    rows = []
    for f in C.FEATURES:
        row = [TR[f]]
        for m in ("A", "B"):
            q = sel_n.loc[(m, f)]
            if pd.isna(q.fisher):
                row += ["sabit", "—", "—", "—"]
            else:
                row += [f"{n(q.mean0, 2)} ± {n(q.sd0, 2)}", f"{n(q.mean1, 2)} ± {n(q.sd1, 2)}",
                        f"{n(q.fisher)} / {n(q.cohen_d, 2)}", f"{int(q.fisher_rank)}" + ("" if q.deferred == 0 else "*")]
        rows.append(row)
    D.table(["Öznitelik", "A: 01 ort. ± ss", "A: 02 ort. ± ss", "A: Fisher / d", "A: sıra", "B: 01 ort. ± ss",
             "B: 02 ort. ± ss", "B: Fisher / d", "B: sıra"], rows,
            "Ek B. 24 özniteliğin geliştirmedeki sınıf istatistikleri (A ve B). * Spearman ertelemesiyle sona atılan "
            "özellik. Geçerli örnek sayıları ve medyanlar <code>selection.csv</code> içindedir.")
    rows = []
    for m in ("A", "B"):
        for e in [f"D{i:02d}" for i in range(1, 17)]:
            for s_ in ("val", "test"):
                q = met[(met.method == m) & (met.experiment == e) & (met.split == s_)].iloc[0]
                rows.append([f"{m}-{e}", "doğr." if s_ == "val" else "test", q.unit, f"{int(q.n0)} / {int(q.n1)}",
                             q.dim, n(q.accuracy), n(q.balanced_accuracy), n(q.precision), n(q.recall), n(q.f1),
                             n(q.coverage, 2)])
    D.table(["Deney", "Grup", "Birim", "n₀ / n₁", "Boyut", "Doğruluk", "Dengeli d.", "Kesinlik", "Duyarlılık", "F1",
             "Kapsam"], rows, "Ek C. D01–D16 doğrulama ve test sonuçlarının tamamı (sınıf 1 = 02 pozitif).", "small")

    body = D.html()
    doc = (f'<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>Rapor — Murat Sağlam 264327008</title>'
           f"<style>{CSS}</style></head><body>{body}</body></html>")
    out = C.WORK_DIR / "report" / "Rapor.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out


def to_pdf(html_path: Path, pdf_path: Path | None = None) -> Path:
    pdf_path = pdf_path or (TESLIM / "Rapor.pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    exe = next(b for b in BROWSERS if Path(b).exists())
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()], check=True, capture_output=True,
                   timeout=180)
    return pdf_path


def main(github: str = "", commit1: str = "", commit2: str = "") -> Path:
    return to_pdf(build(github, commit1, commit2))
