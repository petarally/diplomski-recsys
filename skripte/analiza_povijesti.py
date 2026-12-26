#!/usr/bin/env python3
"""Tocnost po dostupnosti povijesti kupca i pokrivenost kataloga.

Kolaborativni modeli kupca bez povijesti nad filtriranim proizvodima zamjenjuju
popularnoscu zadnjih 30 dana (modeli.REZERVA_DANA). Skripta testne kupce dijeli u tri
skupine i za svaki model racuna NDCG@12 u svakoj skupini te pokrivenost kataloga
(broj razlicitih proizvoda u svim top-12 listama).

  python skripte/analiza_povijesti.py --skup amazon

Ne treba torch ni graficku karticu. Izlaz: generirano/povijest_<skup>.tex
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

KORIJEN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KORIJEN / "skripte" / "preporuke"))
import podaci  # noqa: E402  (izravno, bez paketa preporuke koji ucitava torch)
from obrada_skupova import SKUPOVI, broj  # noqa: E402

# isti redoslijed i zapis brojeva kao u tablice_rezultata.py (koji ucitava torch)
REDOSLIJED = ["popularnost", "ponovljene", "puresvd", "als", "ease", "lightgcn",
              "sadrzajni", "lightfm", "twotower"]


def f(x, dec=4):
    return ("$-$" if round(x, dec) < 0 else "") + broj(abs(x), dec)


SKUPINE = [("bez", "bez povijesti"), ("izvan", "samo izvan filtra"), ("filtar", "s poviješću u filtru")]


def skupine_kupaca(faza):
    k = faza.eval_kupci
    W = faza.matrica(None)[k]
    _, proizvodi = faza.filtar()
    ima = W.getnnz(axis=1) > 0
    ima_J = W[:, np.flatnonzero(proizvodi)].getnnz(axis=1) > 0
    return {"bez": ~ima, "izvan": ima & ~ima_J, "filtar": ima_J}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skup", required=True)
    a = p.parse_args()
    faza = podaci.faza(a.skup, "test")
    maske = skupine_kupaca(faza)
    mapa = KORIJEN / "rezultati" / a.skup
    n_kand = int(faza.kandidati.sum())
    n = len(faza.eval_kupci)

    zaglavlje = " & ".join(f"{ime} ({broj(100 * maske[k].mean(), 0)}\\,\\%)" for k, ime in SKUPINE)
    t = ["\\begin{table}[ht]", "\\centering\\small",
         f"\\caption{{NDCG@12 po dostupnosti povijesti kupca i pokrivenost kataloga, {SKUPOVI[a.skup][0]}. "
         f"Kupci bez povijesti nad filtriranim proizvodima kod kolaborativnih modela dobivaju popularnost "
         f"zadnjih 30 dana; u zagradi je udio od {broj(n)} testnih kupaca. Pokrivenost je broj "
         f"različitih proizvoda (od {broj(n_kand)} kandidata) u svim top-12 listama.}}",
         f"\\label{{tab:povijest_{a.skup}}}",
         "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lcccc}", "\\toprule",
         f"Model & {zaglavlje} & pokrivenost \\\\", "\\midrule"]
    for m in REDOSLIJED:
        if not (mapa / f"{m}.npz").exists():
            continue
        z = np.load(mapa / f"{m}.npz")
        assert np.array_equal(z["kupci"], faza.eval_kupci), m
        nd = z["ndcg@12"]
        pokrivenost = len(np.unique(z["preporuke"][:, :12]))
        ime = json.loads((mapa / f"{m}.json").read_text(encoding="utf-8"))["model"]
        t.append(ime + " & " + " & ".join(f(nd[maske[k]].mean()) if maske[k].any() else "--"
                                          for k, _ in SKUPINE) + f" & {broj(pokrivenost)} \\\\")
    t += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    izlaz = KORIJEN / "generirano" / f"povijest_{a.skup}.tex"
    izlaz.write_text("\n".join(t) + "\n", encoding="utf-8")
    print(f"zapisano {izlaz}")


if __name__ == "__main__":
    main()
