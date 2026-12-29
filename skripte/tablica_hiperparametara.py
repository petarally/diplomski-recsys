#!/usr/bin/env python3
"""Iz polja hp u rezultati/<skup>/<model>.json stvara generirano/hiperparametri.tex
s odabranim hiperparametrima svih modela (ne uredjivati rucno).

  python skripte/tablica_hiperparametara.py
"""
import json
from pathlib import Path

from obrada_skupova import SKUPOVI, broj, znanstveni

KORIJEN = Path(__file__).resolve().parent.parent
REDOSLIJED = ["popularnost", "ponovljene", "puresvd", "als", "ease", "lightgcn",
              "sadrzajni", "lightfm", "twotower"]
OZNAKE = {"dana": "\\Delta", "d": "d", "alfa": "\\alpha", "lam": "\\lambda", "reg": "\\lambda",
          "lr": "\\eta", "tau": "\\tau", "grupa": "B", "h": "h"}


def vrijednost(x):
    if x is None:
        return "\\infty"
    if isinstance(x, int):
        return broj(x)
    if x < 1e-3:
        return znanstveni(x, 1).strip("$")
    return broj(x, 1 if x >= 1 else 3 if x >= 0.01 else 4)


def zapis(model, hp):
    dijelovi = []
    for k, v in hp.items():
        if k == "gubitak":
            dijelovi.append(v.upper())
        else:
            # slojevi propagacije kod LightGCN-a, slojevi tornja kod two-towera
            oznaka = ("K_L" if model == "lightgcn" else "L") if k == "slojevi" else OZNAKE[k]
            dijelovi.append(f"${oznaka}={vrijednost(v)}$")
    return ", ".join(dijelovi)


def main():
    t = ["\\begin{table}[ht]", "\\centering\\small",
         "\\caption[Odabrani hiperparametri]{Hiperparametri odabrani prema NDCG@12 na validacijskom skupu. "
         "Oznake su iz tablice~\\ref{tab:hiperparametri}, a uz njih je $\\eta$ stopa učenja, $\\lambda$ regularizacija, "
         "$B$ veličina grupe i $L$ broj slojeva tornja. Kod modela ponovljenih kupnji na Amazonu $h$ ne utječe na "
         "rezultat, jer se model ondje svodi na popularnost.}",
         "\\label{tab:odabrani_hp}",
         "\\begin{tabularx}{\\textwidth}{l*{3}{>{\\raggedright\\arraybackslash}X}}", "\\toprule",
         "Model & " + " & ".join(ime for ime, _, _ in SKUPOVI.values()) + " \\\\", "\\midrule"]
    for m in REDOSLIJED:
        ime, celije = None, []
        for skup in SKUPOVI:
            f = KORIJEN / "rezultati" / skup / f"{m}.json"
            if not f.exists():
                celije.append("--")
                continue
            j = json.loads(f.read_text(encoding="utf-8"))
            ime = j["model"]
            celije.append(zapis(m, j["hp"]))
        if ime:
            t.append(" & ".join([ime] + celije) + " \\\\")
    t += ["\\bottomrule", "\\end{tabularx}", "\\end{table}"]
    izlaz = KORIJEN / "generirano" / "hiperparametri.tex"
    izlaz.write_text("\n".join(t) + "\n", encoding="utf-8")
    print(f"zapisano {izlaz}")


if __name__ == "__main__":
    main()
