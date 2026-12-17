"""Kontrol 1: görsel tahmin denemesi (yönerge sayfa 9).

Sayısal sonuçlardan önce doğrulamadan sekans başına 5 kare seed ile seçilir, sıra karıştırılır,
dosya adları gizlenir. Geliştirmeden birer etiketli örnek gösterilir. Tahminleri öğrenci kendisi
girer; anahtar dosyası work/ altında saklanır.
"""
from __future__ import annotations

import base64
import io

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C
from . import data as D


def _png_b64(img: np.ndarray, size: int = 640) -> str:
    im = Image.fromarray(img).resize((size, size), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def build() -> pd.DataFrame:
    rng = np.random.default_rng(C.SEED)
    sp = D.load_split()
    picks = []
    for seq in C.SEQUENCES:
        fr = sorted(sp[(sp.sequence == seq) & (sp.split == "val")].frame)
        picks += [(seq, int(t)) for t in rng.choice(fr, C.VISUAL_GUESS_PER_SEQ, replace=False)]
    order = rng.permutation(len(picks))
    key = pd.DataFrame([dict(item=i + 1, sequence=picks[j][0], frame=picks[j][1])
                        for i, j in enumerate(order)])
    examples = []
    for seq in C.SEQUENCES:
        fr = sorted(sp[(sp.sequence == seq) & (sp.split == "dev")].frame)
        examples.append((seq, int(rng.choice(fr))))

    C.ensure_dirs()
    key.to_csv(C.WORK_DIR / "visual_guess_key.csv", index=False)
    pd.DataFrame(examples, columns=["sequence", "frame"]).to_csv(
        C.WORK_DIR / "visual_guess_examples.csv", index=False)

    out = C.REPO_ROOT / "visual_guess"
    out.mkdir(exist_ok=True)
    ex_html = "".join(
        f'<figure><img src="data:image/png;base64,{_png_b64(D.read_raw(s, t))}">'
        f"<figcaption>Etiketli örnek: Sekans {s}</figcaption></figure>" for s, t in examples)
    items = "".join(
        f'<figure><img src="data:image/png;base64,{_png_b64(D.read_raw(r.sequence, r.frame))}">'
        f'<figcaption>Görüntü {r.item}<br>'
        f'<label><input type="radio" name="g{r.item}" value="01"> 01</label> '
        f'<label><input type="radio" name="g{r.item}" value="02"> 02</label></figcaption></figure>'
        for r in key.itertuples())
    html = f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<title>Görsel tahmin denemesi</title><style>
body{{font-family:system-ui,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;color:#1b2733}}
h1{{font-size:22px}} p{{max-width:820px;line-height:1.5}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:16px}}
figure{{margin:0;background:#f3f5f7;padding:8px;border-radius:8px}} img{{width:100%;display:block;background:#000}}
figcaption{{padding:6px 2px;font-size:15px}} label{{margin-right:14px;cursor:pointer}}
button{{font-size:16px;padding:8px 18px;margin:18px 0;cursor:pointer}}
#out{{font-family:monospace;font-size:16px;background:#eef6ee;padding:10px;border-radius:6px;white-space:pre-wrap}}
</style></head><body>
<h1>Görsel tahmin denemesi (kontrol 1)</h1>
<p>Önce iki etiketli örneğe bakın. Ardından on görüntünün her biri için hangi sekanstan geldiğini
seçin. Görüntüler ham 8 bit değerleriyle, hiçbir kontrast ayarı yapılmadan gösterilir. Tahmin bitince
<b>Sonucu göster</b> düğmesine basın ve çıkan satırı Claude'a gönderin. Bu sayfa ham görüntü içerir:
GitHub'a yüklemeyin.</p>
<h2>Geliştirmeden etiketli örnekler</h2><div class="grid">{ex_html}</div>
<h2>Tahmin edilecek görüntüler</h2><div class="grid">{items}</div>
<button onclick="show()">Sonucu göster</button><div id="out"></div>
<script>
function show(){{let s=[];for(let i=1;i<=10;i++){{const v=document.querySelector('input[name=g'+i+']:checked');
s.push(i+':'+(v?v.value:'?'));}}document.getElementById('out').textContent='GORSEL TAHMIN '+s.join(' ');}}
</script></body></html>"""
    (out / "gorsel_tahmin.html").write_text(html, encoding="utf-8")
    return key


def record(answer: str) -> pd.DataFrame:
    """'1:01 2:02 ...' biçimindeki yanıtı kaydeder ve anahtarla birleştirir."""
    key = pd.read_csv(C.WORK_DIR / "visual_guess_key.csv", dtype={"sequence": str})
    guesses = dict(tok.split(":") for tok in answer.replace("GORSEL TAHMIN", "").split())
    key["guess"] = [guesses.get(str(i), "?") for i in key.item]
    key["label"] = key.sequence.map(C.CLASS_OF)
    key["guess_label"] = key.guess.map(C.CLASS_OF)
    key["correct"] = (key.guess == key.sequence).astype(int)
    key.to_csv(C.OUT_DIR / "visual_guess.csv", index=False)
    return key
