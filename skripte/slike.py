#!/usr/bin/env python3
"""Grafovi za poglavlje 8 i primjer preporuka s fotografijama (H&M).

  python skripte/slike.py              # sve slike
  python skripte/slike.py --samo primjer

Ne treba torch ni graficku karticu; cita rezultati/<skup>/*.json, *.npz i ucinkovitost.json.
Modeli kojih jos nema preskacu se, pa se skripta nakon novih rezultata samo ponovno pokrene.
Izlaz: generirano/slika_*.pdf
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

KORIJEN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KORIJEN / "skripte" / "preporuke"))
sys.path.insert(0, str(KORIJEN / "skripte"))
import podaci  # noqa: E402  (izravno, bez paketa preporuke koji ucitava torch)

REZ = KORIJEN / "rezultati"
IZLAZ = KORIJEN / "generirano"
SKUPOVI = [("hm", "H&M"), ("amazon", "Amazon"), ("retailrocket", "RetailRocket")]
REDOSLIJED = ["popularnost", "ponovljene", "puresvd", "als", "ease", "lightgcn",
              "sadrzajni", "lightfm", "twotower"]
KRATKO = {"popularnost": "Popularnost", "ponovljene": "Ponovljene kupnje", "puresvd": "PureSVD",
          "als": "Implicitni ALS", "ease": "EASE", "lightgcn": "LightGCN", "sadrzajni": "Sadržajni",
          "lightfm": "LightFM", "twotower": "Two-tower"}

# boje: jedna serija plava; druga narancasta; referentne linije sive (provjerena zadana paleta)
PLAVA, NARANCASTA, ZELENA = "#257de0", "#f47230", "#008a17"
SIVA, TEKST, TEKST2, MREZA = "#8c8c8c", "#191919", "#555555", "#e6e6e6"
SIRINA = 6.1   # sirina teksta u inchima (15,5 cm)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.6, "axes.labelcolor": TEKST2,
    "xtick.color": TEKST2, "ytick.color": TEKST2, "text.color": TEKST,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def zarez(dec=None):
    """Decimalni zarez; najmanje `dec` decimala, a vise samo ako ih oznaka treba (0,035)."""
    def f(x, _):
        t = f"{x:.4f}".rstrip("0")
        d = max(dec or 0, len(t.split(".")[1]) if "." in t else 0)
        return f"{x:.{d}f}".replace(".", ",")
    return FuncFormatter(f)


def bz(x, dec=4):
    return f"{x:.{dec}f}".replace(".", ",")


def bz_metrika(v):
    """Kao metrika() u tablicama: tocna nula je 0, a vrlo mala vrijednost pise se potencijom."""
    if v == 0:
        return "0"
    if round(v, 4) == 0:
        m, _, e = f"{v:.1e}".partition("e")
        return m.replace(".", ",") + "·10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return bz(v, 3) if v >= 0.0995 else bz(v, 4)


def mreza(ax, os="x"):
    ax.grid(axis=os, color=MREZA, linewidth=0.6)
    ax.set_axisbelow(True)


def modeli(skup):
    return [m for m in REDOSLIJED if (REZ / skup / f"{m}.npz").exists()]


def ucitaj(skup, m):
    return np.load(REZ / skup / f"{m}.npz")


def js(skup, m):
    return json.loads((REZ / skup / f"{m}.json").read_text(encoding="utf-8"))


def bootstrap(x, n=1000, sjeme=0, blok=50):
    """95 % percentilni interval prosjeka (isti postupak kao u tablicama: 1000 uzoraka, sjeme 0)."""
    rng = np.random.default_rng(sjeme)
    pr = []
    for s in range(0, n, blok):
        idx = rng.integers(0, len(x), size=(min(blok, n - s), len(x)))
        pr.append(x[idx].mean(1))
    pr = np.concatenate(pr)
    return np.percentile(pr, [2.5, 97.5])


def spremi(fig, ime):
    put = IZLAZ / f"slika_{ime}.pdf"
    fig.savefig(put)
    fig.savefig(KORIJEN / "rezultati" / "slike_pregled" / f"slika_{ime}.png", dpi=130)
    plt.close(fig)
    print("zapisano", put)


# ---------------------------------------------------------------- 1. tocnost svih modela
def slika_ndcg():
    fig, osi = plt.subplots(1, 3, figsize=(SIRINA, 2.9), sharey=True)
    svi = [m for m in REDOSLIJED if any((REZ / s / f"{m}.npz").exists() for s, _ in SKUPOVI)]
    y = np.arange(len(svi))[::-1]
    for ax, (skup, naslov) in zip(osi, SKUPOVI):
        ms = modeli(skup)
        vr = {m: ucitaj(skup, m)["ndcg@12"] for m in ms}
        sr = {m: v.mean() for m, v in vr.items()}
        najbolji = max(sr, key=sr.get)
        for m in ms:
            yi = y[svi.index(m)]
            lo, hi = bootstrap(vr[m])
            boja = PLAVA if m == najbolji else "#9cc3ef"
            ax.barh(yi, sr[m], height=0.62, color=boja, edgecolor="none")
            ax.errorbar(sr[m], yi, xerr=[[sr[m] - lo], [hi - sr[m]]], fmt="none", ecolor=TEKST2,
                        elinewidth=0.8, capsize=1.8)
        for m in svi:
            if m not in ms:
                ax.text(0.0005, y[svi.index(m)], "nije primjenjiv" if m == "sadrzajni" else "još se računa",
                        va="center", fontsize=6.5, color=SIVA, style="italic")
        ax.axvline(sr["popularnost"], color=SIVA, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_title(naslov, loc="left", fontweight="bold")
        ax.xaxis.set_major_formatter(zarez(2))
        ax.set_xlabel("NDCG@12")
        ax.set_xlim(0, max(sr.values()) * 1.18)
        mreza(ax)
    osi[0].set_yticks(y, [KRATKO[m] for m in svi])
    osi[0].tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=1.2)
    spremi(fig, "ndcg")


# ---------------------------------------------------------------- 2. po dostupnosti povijesti
def maske_povijesti(skup):
    faza = podaci.faza(skup, "test")
    W = faza.matrica(None)[faza.eval_kupci]
    _, proizvodi = faza.filtar()
    ima_J = W[:, np.flatnonzero(proizvodi)].getnnz(axis=1) > 0
    ima = W.getnnz(axis=1) > 0
    return {"bez": ~ima, "filtar": ima_J}


def slika_povijest():
    fig, osi = plt.subplots(1, 3, figsize=(SIRINA, 2.9), sharey=True)
    svi = [m for m in REDOSLIJED if any((REZ / s / f"{m}.npz").exists() for s, _ in SKUPOVI)]
    y = np.arange(len(svi))[::-1]
    for ax, (skup, naslov) in zip(osi, SKUPOVI):
        mk = maske_povijesti(skup)
        udio = {k: v.mean() for k, v in mk.items()}
        for m in modeli(skup):
            nd = ucitaj(skup, m)["ndcg@12"]
            a, b = nd[mk["bez"]].mean(), nd[mk["filtar"]].mean()
            yi = y[svi.index(m)]
            ax.plot([a, b], [yi, yi], color="#c8c8c8", linewidth=1.2, zorder=1)
            ax.scatter([a], [yi], s=26, color=NARANCASTA, zorder=3, edgecolor="white", linewidth=0.6)
            ax.scatter([b], [yi], s=26, color=PLAVA, zorder=3, edgecolor="white", linewidth=0.6)
        ax.set_title(f"{naslov}", loc="left", fontweight="bold", pad=12)
        ax.text(0, 1.01, f"s poviješću u filtru: {round(100 * udio['filtar'])} % kupaca", transform=ax.transAxes,
                fontsize=6.5, color=TEKST2, va="bottom")
        ax.set_xlabel("NDCG@12")
        ax.xaxis.set_major_formatter(zarez(2))
        ax.set_xlim(left=0)
        mreza(ax)
    osi[0].set_yticks(y, [KRATKO[m] for m in svi])
    osi[0].tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], marker="o", linestyle="", color=NARANCASTA, label="kupci bez povijesti"),
         plt.Line2D([], [], marker="o", linestyle="", color=PLAVA, label="kupci s poviješću u filtru")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.97))
    spremi(fig, "povijest")


# ---------------------------------------------------------------- 3. ablacija
def slika_ablacija():
    razine = ["A0", "A1", "A2", "A3", "A4"]
    opis = ["osnova", "+ meta", "+ tekst", "+ slike", "+ vrijeme"]
    mk = maske_povijesti("hm")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(SIRINA, 2.7), gridspec_kw={"width_ratios": [1.45, 1]})
    sr, ci, bez, fil = [], [], [], []
    for r in razine:
        nd = ucitaj("hm", f"twotower_{r}")["ndcg@12"]
        sr.append(nd.mean()); ci.append(bootstrap(nd))
        bez.append(nd[mk["bez"]].mean()); fil.append(nd[mk["filtar"]].mean())
    x = np.arange(len(razine))
    sr = np.array(sr); ci = np.array(ci)
    a1.bar(x, sr, width=0.6, color=PLAVA, edgecolor="none")
    a1.errorbar(x, sr, yerr=[sr - ci[:, 0], ci[:, 1] - sr], fmt="none", ecolor=TEKST2, elinewidth=0.8, capsize=2)
    for xi, v in zip(x, sr):
        a1.text(xi, v + 0.0012, bz(v), ha="center", va="bottom", fontsize=6.5, color=TEKST)
    ref = [(m, KRATKO[m]) for m in ["als", "ponovljene", "lightfm", "popularnost"] if (REZ / "hm" / f"{m}.npz").exists()]
    crte = {"als": (0, (4, 2)), "ponovljene": (0, (1, 1.5)), "lightfm": (0, (6, 2, 1, 2)), "popularnost": (0, (2, 2))}
    vrijednosti = {m: ucitaj("hm", m)["ndcg@12"].mean() for m, _ in ref}
    poz, zadnja = {}, None
    for m in sorted(vrijednosti, key=vrijednosti.get):     # razmakni oznake koje bi se preklopile
        v = vrijednosti[m]
        poz[m] = v if zadnja is None or v - zadnja > 0.0022 else zadnja + 0.0022
        zadnja = poz[m]
    for m, ime in ref:
        v = vrijednosti[m]
        a1.axhline(v, color=SIVA, linestyle=crte[m], linewidth=0.8, zorder=0)
        a1.text(len(razine) - 0.42, poz[m], f"{ime} ({bz(v)})", va="center", ha="left", fontsize=6.3, color=TEKST2)
    a1.set_xticks(x, [f"{r}\n{o}" for r, o in zip(razine, opis)], fontsize=6.8)
    a1.tick_params(axis="x", length=0)
    a1.set_xlim(-0.6, len(razine) - 0.45)
    a1.set_ylabel("NDCG@12")
    a1.yaxis.set_major_formatter(zarez(2))
    a1.set_ylim(0, max(sr.max(), 0.04) * 1.15)
    a1.set_title("a) ukupno, s 95 % intervalom", loc="left", fontsize=8.5)
    mreza(a1, "y")

    w = 0.36
    a2.bar(x - w / 2 - 0.01, bez, width=w, color=NARANCASTA, edgecolor="none", label="bez povijesti (18 %)")
    a2.bar(x + w / 2 + 0.01, fil, width=w, color=PLAVA, edgecolor="none", label="s poviješću (82 %)")
    a2.set_xticks(x, razine)
    a2.tick_params(axis="x", length=0)
    a2.yaxis.set_major_formatter(zarez(2))
    a2.set_title("b) po dostupnosti povijesti kupca", loc="left", fontsize=8.5)
    a2.legend(frameon=False, loc="upper left")
    a2.set_ylim(0, max(fil) * 1.3)
    mreza(a2, "y")
    fig.tight_layout(w_pad=1.0)
    spremi(fig, "ablacija")


# ---------------------------------------------------------------- 4. segmenti (toplinska karta)
SEGMENTI = [("ponovljene", "ponovljene kupnje"), ("nove", "nove kupnje"),
            ("kupci_malo", "kupci s < 5 interakcija"), ("proizvodi_malo", "proizvodi s < 5 interakcija")]


def slika_segmenti():
    svi = [m for m in REDOSLIJED if any((REZ / s / f"{m}.npz").exists() for s, _ in SKUPOVI)]
    visine = [4 if s != "amazon" else 3 for s, _ in SKUPOVI]
    fig, osi = plt.subplots(3, 1, figsize=(SIRINA, 5.6), gridspec_kw={"height_ratios": visine})
    for ax, (skup, naslov) in zip(osi, SKUPOVI):
        segs = [(k, o) for k, o in SEGMENTI if k != "ponovljene" or skup != "amazon"]
        M = np.full((len(segs), len(svi)), np.nan)
        for j, m in enumerate(svi):
            if not (REZ / skup / f"{m}.json").exists():
                continue
            t = js(skup, m)["test"]
            for i, (k, _) in enumerate(segs):
                if k in t and t[k].get("kupaca"):
                    M[i, j] = t[k]["recall@12"]
        rel = M / np.nanmax(M, axis=1, keepdims=True)   # boja: udio najboljeg u retku
        ax.imshow(np.nan_to_num(rel, nan=0), cmap="Blues", vmin=0, vmax=1.08, aspect="auto")
        for i in range(len(segs)):
            for j in range(len(svi)):
                v = M[i, j]
                if np.isnan(v):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=7, color=SIVA)
                    continue
                ax.text(j, i, bz_metrika(v), ha="center", va="center", fontsize=6.6,
                        color="white" if rel[i, j] > 0.55 else TEKST,
                        fontweight="bold" if rel[i, j] == 1 else "normal")
        ax.set_yticks(range(len(segs)), [o for _, o in segs], fontsize=7)
        ax.set_xticks(range(len(svi)), [KRATKO[m].replace(" ", "\n", 1) for m in svi] if ax is osi[0] else [])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=7)
        ax.set_xticks(np.arange(-0.5, len(svi)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(segs)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", length=0)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_ylabel(naslov, fontweight="bold", fontsize=8.5, color=TEKST, labelpad=6)
    fig.tight_layout(h_pad=0.6)
    spremi(fig, "segmenti")


# ---------------------------------------------------------------- 5. tocnost i trosak
def slika_ucinkovitost():
    u = json.loads((REZ / "hm" / "ucinkovitost.json").read_text(encoding="utf-8"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(SIRINA, 2.7), sharey=True)
    pomak = {"popularnost": (5, 3), "puresvd": (-5, -10), "als": (5, 3), "ease": (5, 3), "sadrzajni": (-5, -11),
             "lightfm": (5, 3), "twotower": (-5, 4), "lightgcn": (5, 3)}
    for m, v in u.items():
        if not (REZ / "hm" / f"{m}.npz").exists():
            continue
        nd = ucitaj("hm", m)["ndcg@12"].mean()
        for ax, x in [(a1, v["velicina_mb"]), (a2, v["latencija_p50_ms"])]:
            ax.scatter(x, nd, s=30, color=PLAVA, edgecolor="white", linewidth=0.7, zorder=3)
            dx, dy = (5, -3) if (ax is a2 and m == "twotower") else pomak.get(m, (5, 3))
            ax.annotate(KRATKO[m], (x, nd), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                        ha="right" if dx < 0 else "left", color=TEKST)
    a1.set_xscale("log")
    a1.set_xlabel("veličina modela (MB, logaritamska skala)")
    a1.set_ylabel("NDCG@12 (H&M)")
    a1.yaxis.set_major_formatter(zarez(3))
    a1.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    a2.set_xlabel("latencija upita, medijan (ms)")
    a2.xaxis.set_major_formatter(zarez(1))
    a2.set_xlim(0, max(v["latencija_p50_ms"] for v in u.values()) * 1.15)
    for ax, t in [(a1, "a) točnost i memorija"), (a2, "b) točnost i latencija")]:
        ax.set_title(t, loc="left", fontsize=8.5)
        mreza(ax, "both")
    fig.tight_layout(w_pad=1.5)
    spremi(fig, "ucinkovitost")


# ---------------------------------------------------------------- 6. osjetljivost na hiperparametre
def slika_pretraga():
    skup = "hm"
    ms = [m for m in modeli(skup) if len(js(skup, m).get("pokusaji", [])) > 1]
    fig, ax = plt.subplots(figsize=(SIRINA, 2.7))
    rng = np.random.default_rng(0)
    for i, m in enumerate(ms):
        p = [q["val"]["ndcg@12"] for q in js(skup, m)["pokusaji"] if q.get("val")]
        x = i + rng.uniform(-0.17, 0.17, len(p))
        ax.scatter(x, p, s=14, color="#9cc3ef", edgecolor="none", zorder=2)
        ax.scatter([i], [max(p)], s=40, color=PLAVA, edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_xticks(range(len(ms)), [KRATKO[m].replace(" ", "\n", 1) for m in ms])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("NDCG@12 na validaciji")
    ax.yaxis.set_major_formatter(zarez(3))
    ax.set_ylim(bottom=0)
    mreza(ax, "y")
    h = [plt.Line2D([], [], marker="o", linestyle="", color="#9cc3ef", markersize=4, label="pojedini pokušaj"),
         plt.Line2D([], [], marker="o", linestyle="", color=PLAVA, markersize=6, label="odabrani (najbolji)")]
    ax.legend(handles=h, frameon=False, loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    spremi(fig, "pretraga")


# ---------------------------------------------------------------- 7. primjer preporuka s fotografijama
def slika_primjer(n=6):
    import pandas as pd
    from PIL import Image
    skup = "hm"
    faza = podaci.faza(skup, "test")
    ids = pd.read_parquet(podaci.PREDMEMORIJA / f"{skup}_proizvodi.parquet")["id"].tolist()
    slika = lambda k: podaci.PODACI / "hm" / "images" / str(ids[k])[:3] / f"{ids[k]}.jpg"
    redovi = [m for m in ["als", "twotower", "sadrzajni"] if (REZ / skup / f"{m}.npz").exists()]
    z = {m: ucitaj(skup, m) for m in redovi}
    kupci = z[redovi[0]]["kupci"]
    vid = faza.vidjeni()
    uc = faza.ucenje
    rng = np.random.default_rng(3)
    odabran = None
    for r in rng.permutation(len(kupci)):
        u = int(kupci[r])
        ist = faza.istina[u].indices
        pov = vid[u].indices
        if not (3 <= len(ist) <= n and len(pov) >= n):
            continue
        prep = {m: z[m]["preporuke"][r, :n] for m in redovi}
        # trazi kupca kod kojeg ALS pogadja i proizvod koji ranije nije kupio, a two-tower barem nesto
        nov_pogodak = [k for k in prep["als"] if k in ist and k not in pov]
        if not nov_pogodak or not any(k in ist for k in prep.get("twotower", [])):
            continue
        svi = set(ist) | set(prep["als"]) | set(prep.get("twotower", [])) | set(prep.get("sadrzajni", []))
        if not all(slika(k).exists() for k in svi):
            continue
        odabran = (r, u, ist, prep)
        break
    if odabran is None:
        print("primjer: nije pronaden prikladan kupac"); return
    r, u, ist, prep = odabran
    p = uc[uc["u"] == u].sort_values("t", ascending=False)["i"].drop_duplicates().head(n).tolist()
    red = [("Zadnje kupnje\nu učenju", p), ("Kupljeno u\ntestnom tjednu", list(ist))] + \
          [(KRATKO[m], list(prep[m])) for m in redovi]
    fig, osi = plt.subplots(len(red), n, figsize=(SIRINA, 1.32 * len(red)))
    for i, (naslov, lista) in enumerate(red):
        for j in range(n):
            ax = osi[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j < len(lista):
                k = lista[j]
                im = Image.open(slika(k)).convert("RGB")
                im.thumbnail((240, 320))
                ax.imshow(im)
                pogodak = i >= 2 and k in ist
                if pogodak:
                    for s in ax.spines.values():
                        s.set_visible(True); s.set_color(ZELENA); s.set_linewidth(2.2)
                    ax.set_xlabel("pogodak", fontsize=6.5, color=ZELENA, labelpad=1, fontweight="bold")
            if j == 0:
                ax.set_ylabel(naslov, rotation=0, ha="right", va="center", fontsize=7.5, labelpad=8)
    fig.subplots_adjust(wspace=0.08, hspace=0.32, left=0.16)
    spremi(fig, "primjer")
    print(f"primjer: kupac {u}, redak {r}, testnih kupnji {len(ist)}")


# ---------------------------------------------------------------- 8. sastav testnih kupaca
def slika_sastav():
    fig, ax = plt.subplots(figsize=(SIRINA, 1.55))
    dijelovi = [("bez povijesti", NARANCASTA), ("povijest samo izvan filtra", "#c8c8c8"), ("s poviješću u filtru", PLAVA)]
    for y, (skup, _) in enumerate(SKUPOVI):
        mk = maske_povijesti(skup)
        lijevo = 0
        for (ime, boja), v in zip(dijelovi, [mk["bez"], ~mk["bez"] & ~mk["filtar"], mk["filtar"]]):
            p = 100 * v.mean()
            ax.barh(y, p, left=lijevo, height=0.62, color=boja, edgecolor="white", linewidth=0.8,
                    label=ime if y == 0 else None)
            if p > 6:
                ax.text(lijevo + p / 2, y, f"{round(p)} %", ha="center", va="center", color="white", fontweight="bold")
            lijevo += p
    ax.set_yticks(range(len(SKUPOVI)), [n for _, n in SKUPOVI])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("udio testnih kupaca (%)")
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.52, 1.1))
    fig.tight_layout()
    spremi(fig, "sastav")


# ---------------------------------------------------------------- 9. poredak modela po skupovima
def slika_poredak():
    red = ["hm", "amazon", "retailrocket"]
    mjesto = {}
    for s in red:
        po = sorted(modeli(s), key=lambda m: -js(s, m)["test"]["sve"]["ndcg@12"])
        for k, m in enumerate(po, 1):
            mjesto[m, s] = k
    boje = {"twotower": NARANCASTA, "lightgcn": PLAVA, "als": ZELENA}
    fig, ax = plt.subplots(figsize=(SIRINA, 3.0))
    for m in REDOSLIJED:
        t = [(x, mjesto[m, s]) for x, s in enumerate(red) if (m, s) in mjesto]
        boja = boje.get(m, "#b4b4b4")
        ax.plot(*zip(*t), color=boja, linewidth=2.2 if m in boje else 1.3, zorder=3 if m in boje else 2)
        ax.scatter(*zip(*t), s=125, color=boja, zorder=4, edgecolor="white", linewidth=0.8)
        for x, y in t:
            ax.text(x, y, str(y), ha="center", va="center_baseline", color="white", fontsize=7, fontweight="bold", zorder=5)
        ax.text(t[0][0] - 0.08, t[0][1], KRATKO[m], ha="right", va="center", color=TEKST)
        if t[-1][0] == 2:
            ax.text(2.08, t[-1][1], KRATKO[m], ha="left", va="center", color=TEKST)
    ax.set_xticks(range(3), [dict(SKUPOVI)[s] for s in red], fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(9.5, 0.4)
    for r in ax.spines.values():
        r.set_visible(False)
    fig.tight_layout()
    spremi(fig, "poredak")


SLIKE = {"ndcg": slika_ndcg, "povijest": slika_povijest, "ablacija": slika_ablacija, "segmenti": slika_segmenti,
         "ucinkovitost": slika_ucinkovitost, "pretraga": slika_pretraga, "primjer": slika_primjer,
         "sastav": slika_sastav, "poredak": slika_poredak}

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--samo", nargs="*", choices=list(SLIKE))
    izbor = a.parse_args().samo or list(SLIKE)
    (KORIJEN / "rezultati" / "slike_pregled").mkdir(exist_ok=True)
    for ime in izbor:
        SLIKE[ime]()
