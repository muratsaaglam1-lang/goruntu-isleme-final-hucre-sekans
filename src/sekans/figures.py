"""Rapor şekilleri. Ham görüntü içerenler report_figures/ (GitHub dışı), diğerleri figures/."""
from __future__ import annotations

import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

from . import analysis as AN  # noqa: E402
from . import classify as CL  # noqa: E402
from . import config as C  # noqa: E402
from . import data as D  # noqa: E402
from . import step03_segment as S3  # noqa: E402

COL = {"01": "#2b6cb0", "02": "#dd6b20", "A": "#15324f", "B": "#0f7b7b", 0: "#2b6cb0", 1: "#dd6b20"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})
TR = C.FEATURE_TR


def _save(fig, name: str, raw: bool = False):
    d = C.REPORT_FIG_DIR if raw else C.FIG_DIR
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / name)
    plt.close(fig)
    return d / name


# ---------------------------------------------------------------------------
def flow() -> str:
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, fc, tc="white", fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, wrap=True)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#4a6072", lw=1.2))

    box(1.0, 9.0, 8.0, 0.8, "01 ve 02 • ortak zaman blokları (test 0–16, doğrulama 22–37, geliştirme 43–91)", "#15324f")
    stepsA = ["Gaussian 9×9 → log (p99.9)", "Adaptif Gauss eşik, blok 151,\nC = −1,5·σ̂ (MAD)",
              "open 7 → close 11 → delik doldurma"]
    stepsB = ["Ölçekleme [lo, hi], 256×256 yamalar", "U-Net (16–256 filtre), BCE + Dice,\nST ile eğitim",
              "Sigmoid ≥ 0,50, yamaları birleştirme"]
    ys = [7.6, 6.5, 5.4]
    box(0.5, 8.2, 4.2, 0.55, "A • vize yöntemi + gerekçeli değişiklik", COL["A"])
    box(5.3, 8.2, 4.2, 0.55, "B • sıfırdan eğitilen U-Net", COL["B"])
    for y, a, b in zip(ys, stepsA, stepsB):
        box(0.5, y - 0.45, 4.2, 0.8, a, "#e8eef6", "#15324f")
        box(5.3, y - 0.45, 4.2, 0.8, b, "#e3f1f1", "#0b5656")
    for x in (2.6, 7.4):
        arrow(x, 8.2, x, 8.0)
        arrow(x, 7.15, x, 6.95)
        arrow(x, 6.05, x, 5.85)
        arrow(x, 4.95, x, 4.65)
    box(0.5, 3.7, 9.0, 0.9, "Ortak son işlem (iki yönteme aynen): delik doldurma → alan ≥ 300 px →\n"
        "uzaklık dönüşümü + h-maksimum watershed (σ=2, h=3) → kenara değen nesneleri çıkarma", "#f1f3f5", "#1b2733")
    arrow(5, 3.7, 5, 3.4)
    box(0.5, 2.5, 9.0, 0.85, "Her çekirdekten 24 öznitelik (8 yoğunluk, 8 şekil, 8 GLCM doku; L=32, d=1) + "
        "D15 için çekirdek içi normalize doku", "#f1f3f5", "#1b2733")
    arrow(5, 2.5, 5, 2.2)
    box(0.5, 1.3, 4.3, 0.85, "Çekirdek kararları\nD01–D11, D15 (en yakın merkez / eşik)", COL["A"])
    box(5.2, 1.3, 4.3, 0.85, "Kare kararları\nD12, D16 (oy) • D13, D14 (72 özet)", COL["B"])
    box(0.5, 0.1, 9.0, 0.85, "A ve B karşılaştırması: maske kalitesi, sayım hatası, süre ve sekans tahmini", "#15324f")
    arrow(2.65, 1.3, 2.65, 0.95)
    arrow(7.35, 1.3, 7.35, 0.95)
    return str(_save(fig, "fig01_flow.png"))


def unet_curves() -> str:
    h = pd.read_csv(C.OUT_DIR / "training.csv")
    best = int(h.loc[h.val_dice.idxmax(), "epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, key, title in zip(axes, ["loss", "dice"], ["BCE + Dice kaybı", "Dice (ST)"]):
        ax.plot(h.epoch, h[f"train_{key}"], ".-", label="Eğitim", color=COL["A"])
        ax.plot(h.epoch, h[f"val_{key}"], ".-", label="Doğrulama", color=COL["02"])
        ax.axvline(best, color="grey", ls=":", lw=1)
        ax.set(xlabel="Epoch", title=title)
        ax.legend(frameon=False)
    axes[1].text(best + 0.3, h.val_dice.min(), f"seçilen epoch {best}", color="grey", fontsize=8)
    return str(_save(fig, "fig02_unet_curves.png"))


def _overlay(ax, img, lab, color, vmax):
    ax.imshow(img, cmap="gray", vmin=0, vmax=vmax)
    if lab is not None and lab.max():
        b = find_boundaries(lab, mode="outer")
        rgba = np.zeros(b.shape + (4,))
        rgba[b] = matplotlib.colors.to_rgba(color)
        ax.imshow(rgba)
    ax.axis("off")


def seg_examples(frames_: list[tuple[str, int]] | None = None, crop: int = 512) -> str:
    frames_ = frames_ or [("01", 31), ("02", 22)]
    pre = {m: S3.load_pre(m) for m in S3.METHODS}
    labs = {m: S3.load_labels(m) for m in S3.METHODS}
    from . import postprocess as PP
    fig, axes = plt.subplots(2 * len(frames_), 3, figsize=(9.6, 6.6 * len(frames_)))
    for r0, (s, t) in enumerate(frames_):
        row = list(axes[2 * r0]) + list(axes[2 * r0 + 1])
        k = S3._k(s, t)
        img = D.read_raw(s, t)
        st = D.read_st(s, t)
        gt = D.read_gt(s, t)
        ref = gt if gt is not None and (gt > 0).sum() > 0.5 * (st > 0).sum() else st
        rname = "GT" if ref is gt else "ST"
        H, W = img.shape
        cy, cx = H // 2, W // 2
        sl = np.s_[cy - crop // 2:cy + crop // 2, cx - crop // 2:cx + crop // 2]
        vmax = np.percentile(img, 99.5)
        panels = [("Ham", None, None), (f"Referans ({rname})", ref, "#ffd400"),
                  ("A son işlem öncesi", PP.label8(pre["A"][k]), COL["01"]), ("A son işlem sonrası", labs["A"][k], "#4fc3f7"),
                  ("B son işlem öncesi", PP.label8(pre["B"][k]), COL["02"]), ("B son işlem sonrası", labs["B"][k], "#7ee081")]
        for ax, (title, lab, color) in zip(row, panels):
            _overlay(ax, img[sl], None if lab is None else lab[sl], color, vmax)
            ax.set_title(f"{s}/t{t:03d} • {title}", fontsize=9)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    return str(_save(fig, "fig03_seg_examples.png", raw=True))


def counts(seg: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for ax, s in zip(axes, C.SEQUENCES):
        g = seg[seg.sequence == s]
        ref = g[g.method == "A"].sort_values("frame")
        ax.plot(ref.frame, ref.n_ref, "k-", lw=1.4, label="TRA (gerçek)")
        for m in S3.METHODS:
            gm = g[g.method == m].sort_values("frame")
            ax.plot(gm.frame, gm.n_pred, ".", ms=4, color=COL[m], label=f"{m} tahmini")
        for a, b, name in ((0, 16, "test"), (22, 37, "doğrulama"), (43, 91, "geliştirme")):
            ax.axvspan(a - 0.5, b + 0.5, color="#000", alpha=0.04)
            ax.text((a + b) / 2, ax.get_ylim()[1], name, ha="center", va="top", fontsize=8, color="grey")
        ax.set_ylabel(f"Sekans {s}\nçekirdek sayısı")
    axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    axes[1].set_xlabel("Kare")
    return str(_save(fig, "fig04_counts.png"))


def class_distributions(cells: pd.DataFrame, feats=("mean", "area", "contrast")) -> str:
    dev = cells[cells.split == "dev"]
    fig, axes = plt.subplots(2, len(feats) * 2, figsize=(15, 5.2),
                             gridspec_kw={"width_ratios": [3, 1] * len(feats)})
    for i, m in enumerate(S3.METHODS):
        d = dev[dev.method == m]
        for j, f in enumerate(feats):
            ah, ab = axes[i, 2 * j], axes[i, 2 * j + 1]
            lo, hi = np.nanpercentile(d[f], [0.5, 99.5])
            bins = np.linspace(lo, hi, 40)
            for k, s in ((0, "01"), (1, "02")):
                ah.hist(d.loc[d.label == k, f].dropna(), bins=bins, alpha=0.55, color=COL[s], label=s, density=True)
            ah.set_title(f"{m} • {TR[f]}")
            ab.boxplot([d.loc[d.label == k, f].dropna() for k in (0, 1)], tick_labels=["01", "02"], widths=0.6,
                       flierprops=dict(ms=2, alpha=0.4))
            if j == 0:
                ah.legend(frameon=False)
    fig.tight_layout()
    return str(_save(fig, "fig05_class_distributions.png"))


def best_pair(cells: pd.DataFrame, sep: pd.DataFrame, method: str) -> tuple[str, str, float, float]:
    """Tek başına zayıf iki özelliğin birlikte sağladığı ayrımı bulur (dev üzerinde)."""
    d = cells[(cells.method == method) & (cells.split == "dev")]
    weak = list(sep.sort_values("fisher").feature.head(12))
    X, _ = AN.clean(d, weak, pd.Series(True, index=d.index))
    Z = AN.Scaler(X)(X)
    y = d.label
    acc1 = {}
    for f in Z.columns:
        p = CL.nearest_centroid(CL.centroids(Z[[f]], y), Z[[f]]).pred
        acc1[f] = CL.metrics(y, p)["balanced_accuracy"]
    best = None
    for a, b in itertools.combinations(Z.columns, 2):
        p = CL.nearest_centroid(CL.centroids(Z[[a, b]], y), Z[[a, b]]).pred
        acc = CL.metrics(y, p)["balanced_accuracy"]
        gain = acc - max(acc1[a], acc1[b])
        if best is None or gain > best[2]:
            best = (a, b, gain, acc)
    return best[0], best[1], best[2], best[3]


def scatter_pair(cells: pd.DataFrame, seps: dict) -> tuple[str, list]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    info = []
    for ax, m in zip(axes, S3.METHODS):
        a, b, gain, acc = best_pair(cells, seps[m], m)
        d = cells[(cells.method == m) & (cells.split == "dev")]
        for k, s in ((0, "01"), (1, "02")):
            g = d[d.label == k]
            ax.scatter(g[a], g[b], s=4, alpha=0.35, color=COL[s], label=s)
        ax.set(xlabel=TR[a], ylabel=TR[b], title=f"{m}: iki zayıf özellik birlikte (dev dengeli doğ. {acc:.2f})")
        ax.legend(frameon=False, markerscale=3)
        info.append(dict(method=m, feature_x=a, feature_y=b, gain=gain, pair_bal_acc=acc))
    fig.tight_layout()
    return str(_save(fig, "fig06_scatter_pair.png")), info


def corr_heatmap(cells: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, m in zip(axes, S3.METHODS):
        d = cells[(cells.method == m) & (cells.split == "dev")]
        rho = d[C.FEATURES].corr(method="spearman")
        im = ax.imshow(rho, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(24), [TR[f] for f in C.FEATURES], rotation=90, fontsize=7)
        ax.set_yticks(range(24), [TR[f] for f in C.FEATURES], fontsize=7)
        ax.set_title(f"{m}: Spearman korelasyonu (geliştirme)")
        for i in (7.5, 15.5):
            ax.axhline(i, color="k", lw=0.6)
            ax.axvline(i, color="k", lw=0.6)
    fig.colorbar(im, ax=axes, shrink=0.7)
    return str(_save(fig, "fig07_corr_heatmap.png"))


def rank_plot(seps: dict) -> str:
    fig, ax = plt.subplots(figsize=(7, 5))
    ra = seps["A"].set_index("feature").fisher_rank
    rb = seps["B"].set_index("feature").fisher_rank
    top = sorted(set(ra[ra <= 10].index) | set(rb[rb <= 10].index), key=lambda f: ra.get(f, 99))
    for f in top:
        a, b = ra.get(f, 25), rb.get(f, 25)
        ax.plot([0, 1], [a, b], "-o", color=COL["A"] if a <= b else COL["B"], alpha=0.8)
        ax.text(-0.05, a, f"{TR[f]} ({a})", ha="right", va="center", fontsize=8)
        ax.text(1.05, b, f"({b}) {TR[f]}", ha="left", va="center", fontsize=8)
    ax.set_xlim(-0.6, 1.6)
    ax.invert_yaxis()
    ax.set_xticks([0, 1], ["A (klasik)", "B (U-Net)"])
    ax.set_yticks([])
    ax.set_title("Fisher sıralaması: ilk 10 özelliğin iki yöntemde değişimi")
    ax.spines["left"].set_visible(False)
    return str(_save(fig, "fig08_rank_plot.png"))


def confusion(metrics: pd.DataFrame, exps=("D06", "D07", "D12", "D14", "D15", "D16")) -> str:
    fig, axes = plt.subplots(2, len(exps), figsize=(1.9 * len(exps), 4.4))
    for i, m in enumerate(S3.METHODS):
        for j, e in enumerate(exps):
            ax = axes[i, j]
            r = metrics[(metrics.method == m) & (metrics.experiment == e) & (metrics.split == "test")].iloc[0]
            frame = r.unit == "kare"
            mat = np.array([[r.cm_00, r.cm_01, r.cm_0x], [r.cm_10, r.cm_11, r.cm_1x]])
            if not frame:
                mat = mat[:, :2]
            ax.imshow(mat / mat.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for (a, b), v in np.ndenumerate(mat):
                ax.text(b, a, int(v), ha="center", va="center", fontsize=9,
                        color="white" if v / mat[a].sum() > 0.6 else "black")
            ax.set_xticks(range(mat.shape[1]), ["01", "02", "yok"][:mat.shape[1]])
            ax.set_yticks([0, 1], ["01", "02"])
            ax.set_title(f"{m}-{e} • {'kare' if frame else 'çekirdek'}\nDD={r.balanced_accuracy:.3f}", fontsize=8)
            if j == 0:
                ax.set_ylabel("gerçek")
            if i == 1:
                ax.set_xlabel("tahmin")
    fig.tight_layout()
    return str(_save(fig, "fig09_confusion_test.png"))


def experiments(metrics: pd.DataFrame) -> str:
    exps = [f"D{i:02d}" for i in range(1, 17)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True)
    for ax, s, title in zip(axes, ("val", "test"), ("Doğrulama", "Test")):
        w = 0.38
        for k, m in enumerate(S3.METHODS):
            g = metrics[(metrics.method == m) & (metrics.split == s)].set_index("experiment").reindex(exps)
            ax.bar(np.arange(16) + (k - 0.5) * w, g.balanced_accuracy, w, color=COL[m], label=m)
        ax.set_xticks(range(16), exps, rotation=90)
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set(title=f"{title}: dengeli doğruluk", ylim=(0, 1.05))
    axes[0].legend(frameon=False, ncol=2)
    return str(_save(fig, "fig10_experiments.png"))


def preprocessing(ctrl: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    order = ["ham", "min-maks", "CLAHE"]
    for ax, s in zip(axes, ("val", "test")):
        for k, m in enumerate(S3.METHODS):
            g = ctrl[(ctrl.method == m) & (ctrl.split == s)].set_index("preprocessing").reindex(order)
            ax.bar(np.arange(3) + (k - 0.5) * 0.38, g.balanced_accuracy, 0.38, color=COL[m], label=m)
            for x, v in zip(np.arange(3) + (k - 0.5) * 0.38, g.balanced_accuracy):
                ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_xticks(range(3), order)
        ax.set(title=f"D07 • {'doğrulama' if s == 'val' else 'test'}", ylim=(0, 1.1))
    axes[0].set_ylabel("dengeli doğruluk")
    axes[0].legend(frameon=False)
    return str(_save(fig, "fig11_preprocessing.png"))


def boundary(det: pd.DataFrame) -> str:
    feats = ["area", "perimeter", "circularity", "mean", "contrast", "entropy"]
    fig, axes = plt.subplots(1, 6, figsize=(14, 3))
    for ax, f in zip(axes, feats):
        ax.boxplot([det[f"absdiff_A_{f}"].dropna(), det[f"absdiff_B_{f}"].dropna()], tick_labels=["A", "B"],
                   widths=0.6, flierprops=dict(ms=2))
        ax.set_title(f"|{TR[f]} − GT|", fontsize=9)
    fig.suptitle(f"Sınır hatasının etkisi: iki yöntemin de eşleştiği {len(det)} GT çekirdeği", y=1.04)
    fig.tight_layout()
    return str(_save(fig, "fig12_boundary.png"))


def glcm(summ: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    lab = [f"L={L}, d={d}" for L, d in C.GLCM_GRID]
    for k, m in enumerate(S3.METHODS):
        g = summ[summ.method == m].set_index(["L", "d"]).reindex(C.GLCM_GRID)
        x = np.arange(4) + (k - 0.5) * 0.38
        axes[0].bar(x, g.contrast_fisher, 0.38, color=COL[m], label=m)
        axes[1].bar(x, g.homogeneity_fisher, 0.38, color=COL[m])
        axes[2].bar(x, g.usable_objects / g.objects, 0.38, color=COL[m])
    for ax, t in zip(axes, ("Kontrast: Fisher puanı", "Homojenlik: Fisher puanı", "Kullanılabilir nesne oranı")):
        ax.set_xticks(range(4), lab, rotation=20)
        ax.set_title(t)
    axes[2].set_ylim(0.8, 1.01)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    return str(_save(fig, "fig13_glcm.png"))


def error_gallery(cat: pd.DataFrame, size: int = 160) -> str:
    kinds = ["birleşmiş", "parçalanmış", "fazladan", "kaçırılmış", "yanlış sınıf (D07)"]
    labs = {m: S3.load_labels(m) for m in S3.METHODS}
    fig, axes = plt.subplots(2, len(kinds), figsize=(2.8 * len(kinds), 5.8))
    for i, m in enumerate(S3.METHODS):
        for j, kind in enumerate(kinds):
            ax = axes[i, j]
            ax.axis("off")
            c = cat[(cat.method == m) & (cat.kind == kind)]
            if not len(c):
                ax.set_title(f"{m} • {kind}\n(gözlenmedi)", fontsize=8)
                continue
            s, t, (cy, cx), note = _pick_error(c, kind, labs[m])
            img = D.read_raw(s, t)
            lab = labs[m][S3._k(s, t)]
            tra = D.read_tra(s, t)
            H, W = img.shape
            y0, x0 = np.clip(cy - size // 2, 0, H - size), np.clip(cx - size // 2, 0, W - size)
            sl = np.s_[y0:y0 + size, x0:x0 + size]
            _overlay(ax, img[sl], lab[sl], "#4fc3f7" if m == "A" else "#7ee081", np.percentile(img, 99.5))
            tc = tra[sl]
            for tid in np.unique(tc[tc > 0]):
                yy, xx = np.nonzero(tc == tid)
                ax.plot(xx.mean(), yy.mean(), "+", color="red", ms=7, mew=1.5)
            ax.set_title(f"{m} • {kind}\n{s}/t{t:03d} {note}", fontsize=8)
    return str(_save(fig, "fig14_error_gallery.png", raw=True))


def _pick_error(c: pd.DataFrame, kind: str, labs) -> tuple:
    """Hata türünü en açık gösteren örneği seçer; öncelik test, sonra doğrulama karelerindedir."""
    c = c.assign(_o=c.split.map({"test": 0, "val": 1, "dev": 2})).sort_values(["_o", "sequence", "frame"])
    best = None
    for r in c.head(60).itertuples():
        s, t = r.sequence, int(r.frame)
        lab = labs[S3._k(s, t)]
        tra = D.read_tra(s, t)
        H, W = lab.shape
        if kind == "kaçırılmış":
            yy, xx = np.nonzero(tra == int(r.track_id))
            edge = min(yy.min(), xx.min(), H - 1 - yy.max(), W - 1 - xx.max())
            score, note = edge, "(kenardan uzak)" if edge > 40 else "(kenar kuralı)"
        elif kind == "parçalanmış":
            st = D.read_st(s, t)
            for i in np.unique(st[st > 0]):
                inside = lab[st == i]
                parts = [p for p in np.unique(inside[inside > 0]) if (inside == p).sum() > 0.15 * inside.size]
                if best is None or len(parts) > best[0]:
                    yy, xx = np.nonzero(st == i)
                    best = (len(parts), s, t, (int(yy.mean()), int(xx.mean())), f"({len(parts)} parça)")
            continue
        else:
            yy, xx = np.nonzero(lab == int(r.obj_id))
            if kind == "birleşmiş":
                st = D.read_st(s, t)
                obj = lab == int(r.obj_id)
                ids, inside = np.unique(st[obj & (st > 0)], return_counts=True)
                tot = dict(zip(*np.unique(st[np.isin(st, ids)], return_counts=True)))
                score = int(sum(n >= 0.5 * tot[i] for i, n in zip(ids, inside)))
                note = f"({score} ST çekirdeği)"
            elif kind == "fazladan":
                score, note = len(yy), f"({len(yy)} px)"
            else:
                score, note = 0, ""
        if best is None or score > best[0]:
            best = (score, s, t, (int(yy.mean()), int(xx.mean())), note)
        if kind.startswith("yanlış"):
            break
    return best[1], best[2], best[3], best[4]


def votes_example(preds: pd.DataFrame, method: str = "B") -> tuple[str, dict]:
    d16 = preds[(preds.method == method) & (preds.experiment == "D16") & (preds.split == "test")]
    d15 = preds[(preds.method == method) & (preds.experiment == "D15") & (preds.split == "test")]
    # en çekişmeli kare: oy farkı en küçük
    d16 = d16.assign(margin=(d16.n0 - d16.n1).abs()).sort_values(["margin", "frame"])
    r = d16.iloc[0]
    g = d15[(d15.sequence == r.sequence) & (d15.frame == r.frame)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].bar(["sınıf 0 (01)", "sınıf 1 (02)"], [r.n0, r.n1], color=[COL[0], COL[1]])
    axes[0].set_title(f"{method}-D16 • {r.sequence}/t{int(r.frame):03d}: oylar")
    axes[1].scatter(g.d0, g.d1, c=[COL[int(p)] for p in g.pred], s=18)
    lim = [min(g.d0.min(), g.d1.min()) * 0.9, max(g.d0.max(), g.d1.max()) * 1.05]
    axes[1].plot(lim, lim, "k:", lw=0.8)
    axes[1].set(xlabel="d₀ (01 merkezine uzaklık)", ylabel="d₁ (02 merkezine uzaklık)",
                title="D15 çekirdek uzaklıkları (çizginin altı → 02)")
    fig.tight_layout()
    info = dict(method=method, sequence=r.sequence, frame=int(r.frame), n0=int(r.n0), n1=int(r.n1),
                mean_d0=float(r.mean_d0), mean_d1=float(r.mean_d1), pred=int(r.pred), y_true=int(r.y_true),
                reason=r.reason)
    return str(_save(fig, "fig15_votes_example.png")), info
