#!/usr/bin/env python3
"""Podaci za interaktivni demo u aplikaciji („Isprobaj sam” i karta proizvoda), skup H&M.

  python skripte/demo_podaci.py            # ~3-5 min, bez torcha i graficke kartice

Za N najpopularnijih proizvoda iz testnog razdoblja ucenja (po jedan po kodu proizvoda, sa
slikom) sprema:
  - vektore PureSVD-a (d=128, poluraspad 7 dana, kao u radu ali s manjom dimenzijom), pa demo
    racuna preporuke izravno u pregledniku: z = suma vektora odabranih proizvoda, ocjena = V z;
  - CLIP vektore slika (512, int8), za preporuke „po izgledu”;
  - 2D koordinate (t-SNE) obaju prostora za kartu proizvoda;
  - naziv, vrstu, skupinu, boju i umanjenu fotografiju.
Izlaz: aplikacija/demo.js (const DEMO = ...), fotografije u aplikacija/slike/hm/.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.utils.extmath import randomized_svd

KORIJEN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KORIJEN / "skripte" / "preporuke"))
import podaci  # noqa: E402

N = 2400
KVOTE = {"Ladieswear": 800, "Divided": 450, "Menswear": 450, "Baby/Children": 450, "Sport": 250}   # zbroj = N
D = 128
IZLAZ = KORIJEN / "aplikacija"
SKUPINE = {"Ladieswear": "Žene", "Divided": "Mladi (Divided)", "Menswear": "Muškarci",
           "Baby/Children": "Djeca", "Sport": "Sport"}


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def main():
    faza = podaci.faza("hm", "test")
    kupci, proizvodi = faza.filtar()
    J = np.flatnonzero(proizvodi)
    print("PureSVD na", int(kupci.sum()), "kupaca i", len(J), "proizvoda", flush=True)
    W = faza.matrica(7)[:, J].tocsr()[kupci]
    _, s, Vt = randomized_svd(W, D, random_state=0)
    V = Vt.T.astype(np.float32)                          # (|J|, D)

    ids = pd.read_parquet(podaci.PREDMEMORIJA / "hm_proizvodi.parquet")["id"].astype(str).tolist()
    a = pd.read_csv(podaci.PODACI / "hm" / "articles.csv", dtype={"article_id": str},
                    usecols=["article_id", "product_code", "prod_name", "product_type_name", "product_group_name",
                             "colour_group_name", "index_group_name"]).set_index("article_id")
    pop = faza.popularnost(30)[J]
    redom = np.argsort(-pop, kind="stable")
    odabrani, kodovi, po_odjelu = [], set(), {k: 0 for k in KVOTE}
    for r in redom:     # najpopularniji po odjelu, do kvote; po jedan artikl po kodu proizvoda
        art = ids[J[r]]
        if art not in a.index or pop[r] == 0:
            continue
        m = a.loc[art]
        if m.product_code in kodovi or po_odjelu.get(m.index_group_name, 1e9) >= KVOTE.get(m.index_group_name, 0):
            continue
        if not (podaci.PODACI / "hm" / "images" / art[:3] / f"{art}.jpg").exists():
            continue
        kodovi.add(m.product_code)
        po_odjelu[m.index_group_name] += 1
        odabrani.append(r)
        if len(odabrani) == N:
            break
    print("po odjelu:", po_odjelu)
    odabrani = np.array(odabrani)
    print("odabrano", len(odabrani), flush=True)

    Vs = V[odabrani]
    E = np.load(podaci.PREDMEMORIJA / "hm_slika.npy")[J[odabrani]].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    E8 = np.clip(np.round(E * 127), -127, 127).astype(np.int8)

    def karta(X):
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        Y = TSNE(2, perplexity=35, init="pca", metric="cosine", random_state=0).fit_transform(X)
        Y -= Y.min(0)
        return np.round(Y / Y.max(0) * 1000).astype(int)
    print("t-SNE ...", flush=True)
    k_svd, k_clip = karta(Vs), karta(E)

    (IZLAZ / "slike" / "hm").mkdir(parents=True, exist_ok=True)
    proizvodi_ = []
    for n, r in enumerate(odabrani):
        art = ids[J[r]]
        m = a.loc[art]
        cilj = IZLAZ / "slike" / "hm" / f"{art}.jpg"
        if not cilj.exists():
            im = Image.open(podaci.PODACI / "hm" / "images" / art[:3] / f"{art}.jpg").convert("RGB")
            im.thumbnail((160, 220))
            im.save(cilj, quality=85)
        proizvodi_.append({"ime": m.prod_name, "vrsta": m.product_type_name, "skupina": SKUPINE.get(m.index_group_name, m.index_group_name),
                           "boja": m.colour_group_name, "slika": f"slike/hm/{art}.jpg", "pop": int(pop[r]),
                           "k1": [int(x) for x in k_svd[n]], "k2": [int(x) for x in k_clip[n]]})
    demo = {"n": len(odabrani), "d": D, "svd": b64(Vs), "clip": b64(E8), "proizvodi": proizvodi_,
            "skupine": list(SKUPINE.values()), "n_katalog": int(len(ids)), "n_kupaca": int(kupci.sum())}
    (IZLAZ / "demo.js").write_text("const DEMO = " + json.dumps(demo, ensure_ascii=False) + ";\n", encoding="utf-8")
    print("zapisano", IZLAZ / "demo.js", round((IZLAZ / "demo.js").stat().st_size / 1e6, 1), "MB")

    # provjera: koliko od 10 najblizih susjeda dijeli odjel / skupinu proizvoda (cistoca susjedstva)
    Vn = Vs / (np.linalg.norm(Vs, axis=1, keepdims=True) + 1e-9)
    odjel = np.array([a.loc[ids[J[r]]].index_group_name for r in odabrani])
    grupa = np.array([a.loc[ids[J[r]]].product_group_name for r in odabrani])
    for ime_, X in [("ponasanje", Vn), ("slika", E)]:
        S_ = X @ X.T
        np.fill_diagonal(S_, -np.inf)
        nn = np.argsort(-S_, axis=1)[:, :10]
        print(ime_, "isti odjel", round(float((odjel[nn] == odjel[:, None]).mean()), 3),
              "ista skupina proizvoda", round(float((grupa[nn] == grupa[:, None]).mean()), 3))
    vr, br = np.unique(odjel, return_counts=True)
    print("nasumicno isti odjel", round(float(((br / br.sum()) ** 2).sum()), 3))
    for i in [0, 50, 300]:
        s1 = np.argsort(-(Vs @ Vs[i]))[1:6]
        s2 = np.argsort(-(E @ E[i]))[1:6]
        print(proizvodi_[i]["ime"], "|", [proizvodi_[j]["ime"] for j in s1], "|", [proizvodi_[j]["ime"] for j in s2])


if __name__ == "__main__":
    main()
