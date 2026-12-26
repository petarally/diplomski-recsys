#!/usr/bin/env python3
"""Sadrzajni vektori proizvoda (zamrznuti enkoderi), poravnati s kodovima proizvoda iz podaci.ucitaj.

  python skripte/embeddinzi.py --skup amazon --vrsta tekst
  python skripte/embeddinzi.py --skup hm --vrsta tekst
  python skripte/embeddinzi.py --skup hm --vrsta slika

Izlaz: podaci/obradjeno/<skup>_<vrsta>.npy, oblik (n_proizvoda, d), float16, L2-normirano;
redak je nula ako proizvod nema teksta ili slike.
"""
import argparse
import json
import os

# Paket `kernels` nije instaliran (Windows blokira njegov _rust.pyd), pa ga transformers ne smije traziti.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch  # prije pandasa (Windows)
import numpy as np
import pandas as pd

from preporuke import podaci

TEKST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SLIKA_MODEL = "clip-ViT-B-32"


def tekstovi_amazon():
    t = {}
    with open(podaci.PODACI / "amazon" / "meta_Video_Games.jsonl", encoding="utf-8") as f:
        for redak in f:
            m = json.loads(redak)
            dijelovi = [m.get("title") or ""] + list(m.get("features") or []) + list(m.get("description") or [])
            t[m["parent_asin"]] = " ".join(d for d in dijelovi if d)[:1000]
    return t


def tekstovi_hm():
    a = pd.read_csv(podaci.PODACI / "hm" / "articles.csv", dtype={"article_id": str})
    stupci = ["prod_name", "product_type_name", "colour_group_name", "graphical_appearance_name",
              "section_name", "detail_desc"]
    return dict(zip(a["article_id"], a[stupci].fillna("").astype(str).agg(". ".join, axis=1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skup", required=True, choices=["amazon", "hm"])
    p.add_argument("--vrsta", required=True, choices=["tekst", "slika"])
    p.add_argument("--uredjaj", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    podaci.ucitaj(a.skup)   # osigurava kodiranje i popis proizvoda
    ids = pd.read_parquet(podaci.PREDMEMORIJA / f"{a.skup}_proizvodi.parquet")["id"].tolist()
    from sentence_transformers import SentenceTransformer

    if a.vrsta == "tekst":
        izvor = tekstovi_amazon() if a.skup == "amazon" else tekstovi_hm()
        imaju = [k for k, i in enumerate(ids) if izvor.get(i)]
        ulaz = [izvor[ids[k]] for k in imaju]
        model = SentenceTransformer(TEKST_MODEL, device=a.uredjaj)
    else:
        from PIL import Image
        if a.skup != "hm":
            raise SystemExit("slike su lokalno dostupne samo za H&M")
        putanje = [podaci.PODACI / "hm" / "images" / i[:3] / f"{i}.jpg" for i in ids]
        imaju = [k for k, pt in enumerate(putanje) if pt.exists()]
        ulaz = [putanje[k] for k in imaju]
        model = SentenceTransformer(SLIKA_MODEL, device=a.uredjaj)

    print(f"{a.skup}/{a.vrsta}: {len(imaju)} od {len(ids)} proizvoda", flush=True)
    E = np.zeros((len(ids), model.get_sentence_embedding_dimension()), dtype=np.float16)
    korak = 4096 if a.vrsta == "tekst" else 512
    for s in range(0, len(imaju), korak):
        dio = ulaz[s:s + korak]
        if a.vrsta == "slika":
            dio = [Image.open(pt).convert("RGB") for pt in dio]
        E[imaju[s:s + korak]] = model.encode(dio, batch_size=64, normalize_embeddings=True,
                                             convert_to_numpy=True).astype(np.float16)
        print(f"  {min(s + korak, len(imaju))}/{len(imaju)}", flush=True)
    np.save(podaci.PREDMEMORIJA / f"{a.skup}_{a.vrsta}.npy", E)


if __name__ == "__main__":
    main()
