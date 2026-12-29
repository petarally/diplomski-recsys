#!/usr/bin/env python3
"""Iz rezultati/<skup>/*.json stvara generirano/rezultati_<skup>.tex, segmenti_<skup>.tex i,
ako postoje razine A0-A4, ablacija_<skup>.tex (ne uredjivati rucno).

  python skripte/tablice_rezultata.py --skup amazon
"""
import argparse
import json
from pathlib import Path

import numpy as np

from preporuke.metrike import bootstrap   # prvi, jer ucitava torch prije pandasa
from obrada_skupova import SKUPOVI, broj, metrika

KORIJEN = Path(__file__).resolve().parent.parent
REDOSLIJED = ["popularnost", "ponovljene", "puresvd", "als", "ease", "lightgcn",
              "sadrzajni", "lightfm", "twotower"]
USPOREDBA = "popularnost"
# dodatni redci samo u tablici tocnosti: iza kojeg modela dolazi koji
DODATNI = {"hm": {"twotower": "twotower_A3"}}


def f(x, dec=4):
    if x is None:
        return "--"
    return ("$-$" if x < 0 else "") + metrika(abs(x), dec)


def zapisi(ime, skup, t):
    izlaz = KORIJEN / "generirano" / f"{ime}_{skup}.tex"
    izlaz.write_text("\n".join(t).rstrip() + "\n", encoding="utf-8")
    print(f"zapisano {izlaz}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skup", required=True)
    a = p.parse_args()
    mapa = KORIJEN / "rezultati" / a.skup
    ime_skupa = SKUPOVI[a.skup][0]
    modeli = [m for m in REDOSLIJED if (mapa / f"{m}.json").exists()]
    rez = {m: json.loads((mapa / f"{m}.json").read_text(encoding="utf-8")) for m in modeli}
    osnova = np.load(mapa / f"{USPOREDBA}.npz") if USPOREDBA in modeli else None

    t = ["\\begin{table}[ht]", "\\centering\\small",
         f"\\caption[Točnost modela, {ime_skupa}]{{Točnost modela na testnom skupu {ime_skupa}; zadnji stupac je razlika "
         f"NDCG@12 prema popularnosti s 95\\,\\% bootstrap intervalom}}",
         f"\\label{{tab:rezultati_{a.skup}}}",
         "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lcccccc}", "\\toprule",
         "Model & Recall@12 & NDCG@12 & MAP@12 & Recall@50 & NDCG@50 & $\\Delta$NDCG@12 \\\\",
         "\\midrule"]
    redci = []
    for m in modeli:
        redci.append((m, rez[m]))
        dodatni = DODATNI.get(a.skup, {}).get(m)
        if dodatni and (mapa / f"{dodatni}.json").exists():
            redci.append((dodatni, json.loads((mapa / f"{dodatni}.json").read_text(encoding="utf-8"))))
    for m, r in redci:
        s = r["test"]["sve"]
        razlika = "--"
        if osnova is not None and m != USPOREDBA:
            d, lo, hi = bootstrap(np.load(mapa / f"{m}.npz")["ndcg@12"], osnova["ndcg@12"])
            razlika = f"{f(d)} [{f(lo)}; {f(hi)}]"
        t.append(" & ".join([r["model"], f(s["recall@12"]), f(s["ndcg@12"]), f(s["map@12"]),
                             f(s["recall@50"]), f(s["ndcg@50"]), razlika]) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]

    # najbolji model (po testnom NDCG@12) prema sljedecima po redu, parovi po kupcu
    poredak = sorted(modeli, key=lambda m: -rez[m]["test"]["sve"]["ndcg@12"])
    if len(poredak) > 1:
        prvi_m = poredak[0]
        a_prvi = np.load(mapa / f"{prvi_m}.npz")["ndcg@12"]
        t += ["\\begin{table}[ht]", "\\centering\\small",
              f"\\caption[Najbolji model prema sljedećima, {ime_skupa}]{{Razlika NDCG@12 između najboljeg modela ({rez[prvi_m]['model']}) i sljedećih "
              f"po redu, {ime_skupa}, s 95\\,\\% bootstrap intervalom}}",
              f"\\label{{tab:parovi_{a.skup}}}",
              "\\begin{tabular}{lcc}", "\\toprule",
              "Model & NDCG@12 & razlika prema najboljem \\\\", "\\midrule"]
        for m in poredak[1:4]:
            d, lo, hi = bootstrap(a_prvi, np.load(mapa / f"{m}.npz")["ndcg@12"])
            t.append(f"{rez[m]['model']} & {f(rez[m]['test']['sve']['ndcg@12'])} & "
                     f"{f(d)} [{f(lo)}; {f(hi)}] \\\\")
        t += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    seg = [("ponovljene", "ponovljene"), ("nove", "nove"),
           ("kupci_malo", "kupci ($<5$)"), ("proizvodi_malo", "proizvodi ($<5$)")]
    prvi = rez[modeli[0]]["test"]
    zapisi("rezultati", a.skup, t)
    t = ["\\begin{table}[ht]", "\\centering\\small",
          f"\\caption[Recall@12 po segmentima, {ime_skupa}]{{Recall@12 po segmentima, {ime_skupa} (u zagradi broj kupaca u segmentu)}}",
          f"\\label{{tab:segmenti_{a.skup}}}",
          "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lcccc}", "\\toprule",
          "Model & " + " & ".join(f"{n} ({broj(prvi[k]['kupaca'])})" for k, n in seg) + " \\\\",
          "\\midrule"]
    for m in modeli:
        s = rez[m]["test"]
        t.append(rez[m]["model"] + " & " + " & ".join(
            "--" if s[k]["recall@12"] is None else metrika(s[k]["recall@12"]) for k, _ in seg) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    zapisi("segmenti", a.skup, t)

    # ablacija two-tower modela (ako postoje rezultati za razine)
    razine = [("A0", "ID i povijest"), ("A1", "+ metapodaci"), ("A2", "+ tekst"), ("A3", "+ slike"),
              ("A4", "+ vrijeme")] + [(f"bez_{z}", f"A4 bez: {n}") for z, n in
                                     [("meta", "metapodaci"), ("tekst", "tekst"), ("slika", "slike"), ("vrijeme", "vrijeme")]]
    abl = [(r, n, json.loads((mapa / f"twotower_{r}.json").read_text(encoding="utf-8")))
           for r, n in razine if (mapa / f"twotower_{r}.json").exists()]
    if abl:
        A0 = np.load(mapa / "twotower_A0.npz") if (mapa / "twotower_A0.npz").exists() else None
        bez = " (kod varijanti bez jedne skupine: prema A4)" if any(r.startswith("bez") for r, _, _ in abl) else ""
        t = ["\\begin{table}[ht]", "\\centering\\small",
              f"\\caption[Ablacija značajki two-tower modela, {ime_skupa}]{{Ablacija značajki two-tower modela, {ime_skupa}; razlike NDCG@12 prema A0 i prema "
              f"prethodnoj razini{bez} s 95\\,\\% bootstrap intervalom}}",
              f"\\label{{tab:ablacija_{a.skup}}}",
              "\\resizebox{\\textwidth}{!}{\\begin{tabular}{llccccc}", "\\toprule",
              "Razina & Značajke & Recall@12 & NDCG@12 & MAP@12 & $\\Delta$ prema A0 & $\\Delta$ prema prethodnoj \\\\",
              "\\midrule"]

        def razlika(r, prema):
            if prema is None or not (mapa / f"twotower_{prema}.npz").exists():
                return "--"
            d, lo, hi = bootstrap(np.load(mapa / f"twotower_{r}.npz")["ndcg@12"],
                                  np.load(mapa / f"twotower_{prema}.npz")["ndcg@12"])
            return f"{f(d)} [{f(lo)}; {f(hi)}]"

        for r, n, j in abl:
            s = j["test"]["sve"]
            prema_a0 = razlika(r, "A0") if A0 is not None and r != "A0" else "--"
            prethodna = (f"A{int(r[1]) - 1}" if r != "A0" else None) if r.startswith("A") else "A4"
            oznaka = r if r.startswith("A") else "--"
            t.append(" & ".join([oznaka, n, f(s["recall@12"]), f(s["ndcg@12"]), f(s["map@12"]),
                                 prema_a0, razlika(r, prethodna) if r not in ("A0", "A1") else "--"]) + " \\\\")
        t += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
        zapisi("ablacija", a.skup, t)


if __name__ == "__main__":
    main()
