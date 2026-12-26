#!/usr/bin/env python3
"""Gradi interaktivnu aplikaciju za prezentaciju i obranu: aplikacija/index.html (radi bez servera).

  python skripte/aplikacija.py                  # svi skupovi za koje postoje rezultati
  python skripte/aplikacija.py --skupovi amazon

Za svaki skup bira do 3 x N_PO_SKUPINI testnih kupaca (nasumicni, s malo interakcija, s novim
ili ponovljenim proizvodima medju kupnjama) i sprema njihovu povijest, stvarne kupnje i top-12
preporuke svih modela (iz rezultati/<skup>/<model>.npz). Fotografije H&M kopiraju se umanjene.
"""
import argparse
import json

import torch  # noqa: F401  (prije pandasa, Windows)
import numpy as np
import pandas as pd
from PIL import Image

from preporuke import podaci
from preporuke.podaci import PRAG
from obrada_skupova import SKUPOVI

IZLAZ = podaci.KORIJEN / "aplikacija"
MODELI = ["popularnost", "ponovljene", "puresvd", "als", "ease", "lightgcn", "sadrzajni", "lightfm", "twotower"]
N_PO_SKUPINI = 100
K = 12
POVIJEST = 12


def info_proizvoda(skup, kodovi, ids):
    """Rjecnik kod -> {ime, opis, slika} za zadane kodove proizvoda."""
    trazeni = {ids[k]: k for k in kodovi}
    info = {}
    if skup == "amazon":
        with open(podaci.PODACI / "amazon" / "meta_Video_Games.jsonl", encoding="utf-8") as f:
            for redak in f:
                m = json.loads(redak)
                k = trazeni.get(m["parent_asin"])
                if k is None:
                    continue
                slike = m.get("images") or []
                info[k] = {"ime": (m.get("title") or m["parent_asin"])[:90],
                           "opis": " · ".join(x for x in [m.get("store"), f"${m['price']}" if m.get("price") else None] if x),
                           "slika": slike[0].get("large") or slike[0].get("thumb") if slike else None}
    elif skup == "hm":
        a = pd.read_csv(podaci.PODACI / "hm" / "articles.csv", dtype={"article_id": str},
                        usecols=["article_id", "prod_name", "product_type_name", "colour_group_name", "index_name"])
        a = a[a["article_id"].isin(trazeni)]
        (IZLAZ / "slike" / "hm").mkdir(parents=True, exist_ok=True)
        for r in a.itertuples():
            k = trazeni[r.article_id]
            izvor = podaci.PODACI / "hm" / "images" / r.article_id[:3] / f"{r.article_id}.jpg"
            slika = None
            if izvor.exists():
                cilj = IZLAZ / "slike" / "hm" / f"{r.article_id}.jpg"
                if not cilj.exists():
                    im = Image.open(izvor).convert("RGB")
                    im.thumbnail((160, 220))
                    im.save(cilj, quality=85)
                slika = f"slike/hm/{r.article_id}.jpg"
            info[k] = {"ime": r.prod_name, "opis": f"{r.product_type_name} · {r.colour_group_name} · {r.index_name}",
                       "slika": slika}
    for k in kodovi:
        info.setdefault(k, {"ime": f"Proizvod {ids[k]}", "opis": "", "slika": None})
    return info


def skup_podaci(skup, rng):
    mapa = podaci.KORIJEN / "rezultati" / skup
    modeli = [m for m in MODELI if (mapa / f"{m}.npz").exists() and (mapa / f"{m}.json").exists()]
    if not modeli:
        return None
    f = podaci.faza(skup, "test")
    npz = {m: np.load(mapa / f"{m}.npz") for m in modeli}
    kupci = npz[modeli[0]]["kupci"]
    for m in modeli:
        assert np.array_equal(npz[m]["kupci"], kupci), m
    js = {m: json.loads((mapa / f"{m}.json").read_text(encoding="utf-8")) for m in modeli}

    ist = f.istina[kupci]
    # dostupnost povijesti (kao analiza_povijesti.py): bez ikakve povijesti / s poviješću nad filtriranim proizvodima
    W = f.matrica(None)[kupci]
    _, u_filtru_p = f.filtar()
    bez_povijesti = W.getnnz(axis=1) == 0
    u_filtru = W[:, np.flatnonzero(u_filtru_p)].getnnz(axis=1) > 0
    vid = f.vidjeni()
    br_k = f.broj_kupca()[kupci]
    br_p = f.broj_proizvoda()
    novi = np.array([(br_p[ist[r].indices] == 0).any() for r in range(len(kupci))])
    ponovljeni = np.asarray(ist.multiply(vid[kupci]).sum(axis=1)).ravel() > 0
    skupine = {"nasumični": np.arange(len(kupci)), "malo interakcija": np.flatnonzero(br_k < PRAG),
               "novi proizvodi": np.flatnonzero(novi), "ponovljene kupnje": np.flatnonzero(ponovljeni)}
    odabrani = {}
    for ime, kandidati in skupine.items():
        if len(kandidati):
            for r in rng.choice(kandidati, size=min(N_PO_SKUPINI, len(kandidati)), replace=False):
                odabrani.setdefault(int(r), []).append(ime)
    redci = np.array(sorted(odabrani))

    uc = f.ucenje[f.ucenje["u"].isin(kupci[redci])].sort_values("t", ascending=False)
    povijest = {u: g["i"].drop_duplicates().head(POVIJEST).tolist() for u, g in uc.groupby("u")}

    kodovi = set()
    lista = []
    for r in redci:
        u = int(kupci[r])
        istina = ist[r].indices.tolist()
        pov = povijest.get(u, [])
        prep = {m: npz[m]["preporuke"][r, :K].tolist() for m in modeli}
        kodovi.update(istina, pov, *prep.values())
        lista.append({"id": u, "skupine": odabrani[int(r)], "broj_interakcija": int(br_k[r]),
                      "u_filtru": bool(u_filtru[r]),
                      "povijest": pov, "istina": istina, "preporuke": prep,
                      "metrike": {m: {"recall": round(float(npz[m]["recall@12"][r]), 4),
                                      "ndcg": round(float(npz[m]["ndcg@12"][r]), 4)} for m in modeli}})
    ids = pd.read_parquet(podaci.PREDMEMORIJA / f"{skup}_proizvodi.parquet")["id"].tolist()
    info = info_proizvoda(skup, sorted(kodovi), ids)
    novi_p = {k for k in kodovi if br_p[k] == 0}
    for k, v in info.items():
        v["novi"] = k in novi_p
    return {
        "ime": SKUPOVI[skup][0].replace("\\&", "&"),
        "udio_povijest": round(float(u_filtru.mean()), 4),
        "udio_bez": round(float(bez_povijesti.mean()), 4),
        "n_kandidata": int(f.kandidati.sum()),
        "modeli": [{"kljuc": m, "ime": js[m]["model"], "ukupno": js[m]["test"]["sve"],
                    "pogodak": round(float((npz[m]["recall@12"] > 0).mean()), 5),   # udio kupaca s barem jednim pogotkom
                    "pogodak_povijest": round(float((npz[m]["recall@12"][u_filtru] > 0).mean()), 5),
                    "povijest": {"bez": round(float(npz[m]["ndcg@12"][bez_povijesti].mean()), 5),
                                 "filtar": round(float(npz[m]["ndcg@12"][u_filtru].mean()), 5)},
                    "segmenti": {s: js[m]["test"][s].get("recall@12") for s in js[m]["test"] if s != "sve"}}
                   for m in modeli],
        "kupci": lista,
        "proizvodi": {str(k): v for k, v in info.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skupovi", nargs="+", default=["hm", "amazon", "retailrocket"])
    a = p.parse_args()
    IZLAZ.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    sve = {}
    for s in a.skupovi:
        d = skup_podaci(s, rng)
        if d:
            sve[s] = d
            print(f"{s}: {len(d['kupci'])} kupaca, {len(d['modeli'])} modela, {len(d['proizvodi'])} proizvoda", flush=True)
    (IZLAZ / "podaci.js").write_text("const PODACI = " + json.dumps(sve, ensure_ascii=False) + ";\n", encoding="utf-8")
    predlozak = podaci.KORIJEN / "skripte" / "aplikacija_predlozak.html"
    (IZLAZ / "index.html").write_text(predlozak.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"otvoriti {IZLAZ / 'index.html'}")


if __name__ == "__main__":
    main()
