#!/usr/bin/env python3
"""Obrada skupova podataka: ciscenje, kronoloska podjela, statistike i grafovi.

Pokretanje iz korijena projekta:  python3 skripte/obrada_skupova.py
Obradjuju se skupovi cije datoteke postoje u mapi podaci/:
  podaci/amazon/       Video_Games.csv, meta_Video_Games.jsonl
  podaci/hm/           transactions_train.csv, articles.csv, customers.csv
  podaci/retailrocket/ events.csv
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DAN = 24 * 3600
# Duljina testnog razdoblja u danima. Amazon pri kraju skupa ima vrlo malo recenzija
# (zadnji tjedan samo stotinjak), pa se za njega uzima godina dana.
TEST_DANA = {"hm": 7, "amazon": 365, "retailrocket": 7}
PRAG = 5  # "malo interakcija": manje od PRAG u skupu za ucenje


# ---------- ucitavanje: svaki skup daje stupce user, item, time, event ----------

def ucitaj_amazon(mapa):
    df = pd.read_csv(mapa / "Video_Games.csv",
                     usecols=["user_id", "parent_asin", "timestamp"],
                     dtype={"user_id": "category", "parent_asin": "category"})
    df = df.rename(columns={"user_id": "user", "parent_asin": "item"})
    df["time"] = pd.to_datetime(df.pop("timestamp"), unit="ms")
    df["event"] = "recenzija"
    return df


def ucitaj_hm(mapa):
    df = pd.read_csv(mapa / "transactions_train.csv",
                     usecols=["t_dat", "customer_id", "article_id"],
                     dtype={"customer_id": "category", "article_id": "category"},
                     parse_dates=["t_dat"])
    df = df.rename(columns={"customer_id": "user", "article_id": "item", "t_dat": "time"})
    df["event"] = "kupnja"
    return df


def ucitaj_retailrocket(mapa):
    df = pd.read_csv(mapa / "events.csv",
                     usecols=["timestamp", "visitorid", "event", "itemid"])
    df = df.rename(columns={"visitorid": "user", "itemid": "item"})
    df["time"] = pd.to_datetime(df.pop("timestamp"), unit="ms")
    df["user"] = df["user"].astype("category")
    df["item"] = df["item"].astype("category")
    return df


SKUPOVI = {
    "hm": ("H\\&M", "transactions_train.csv", ucitaj_hm),
    "amazon": ("Amazon (Video Games)", "Video_Games.csv", ucitaj_amazon),
    "retailrocket": ("RetailRocket", "events.csv", ucitaj_retailrocket),
}


# ---------- statistike ----------

def filtriraj(df, k=PRAG):
    """Ponavlja uklanjanje dok svaki kupac i proizvod nemaju barem k dogadaja."""
    d = df[["user", "item"]].astype(str)
    while len(d):
        dobri = (d.groupby("user")["item"].transform("size") >= k) & \
                (d.groupby("item")["user"].transform("size") >= k)
        if dobri.all():
            break
        d = d[dobri]
    return d


def statistike(df, test_dana=7):
    """Ocekuje stupce user, item, time, event. Vraca (rjecnik, ociscena tablica)."""
    ucitano = len(df)
    # H&M ima samo datum i vise istih redaka znaci vise kupljenih komada: ne brisu se.
    if not (df["event"] == "kupnja").all():
        df = df.drop_duplicates(["user", "item", "time", "event"])

    po_kupcu = df.groupby("user", observed=True).size()
    po_proizvodu = df.groupby("item", observed=True).size()
    parovi = len(df[["user", "item"]].drop_duplicates())

    granica = df["time"].max() - pd.Timedelta(days=test_dana)
    ucenje = df[df["time"] <= granica]
    test = df[df["time"] > granica]
    # Testni primjeri su jedinstveni parovi (kupac, proizvod).
    tp = test[["user", "item"]].drop_duplicates().astype(str)
    stari = ucenje[["user", "item"]].drop_duplicates()
    stari = stari[stari["user"].isin(test["user"]) & stari["item"].isin(test["item"])].astype(str)
    ponovljeni = len(tp.merge(stari, on=["user", "item"]))
    n_kupac = ucenje.groupby("user", observed=True).size()
    n_proizvod = ucenje.groupby("item", observed=True).size()
    n_kupac.index = n_kupac.index.astype(str)
    n_proizvod.index = n_proizvod.index.astype(str)
    test_kupci = pd.Series(tp["user"].unique())
    test_proizvodi = pd.Series(tp["item"].unique())

    f = filtriraj(ucenje)

    s = {
        "test_dana": test_dana,
        "filtar_dogadaji": len(f),
        "filtar_kupci": int(f["user"].nunique()),
        "filtar_proizvodi": int(f["item"].nunique()),
        "ucitano": ucitano,
        "dogadaji": len(df),
        "kupci": int(len(po_kupcu)),
        "proizvodi": int(len(po_proizvodu)),
        "parovi": parovi,
        "gustoca_posto": 100 * parovi / (len(po_kupcu) * len(po_proizvodu)),
        "od": str(df["time"].min().date()),
        "do": str(df["time"].max().date()),
        "medijan_po_kupcu": float(po_kupcu.median()),
        "medijan_po_proizvodu": float(po_proizvodu.median()),
        "kupci_ispod_praga_posto": 100 * float((po_kupcu < PRAG).mean()),
        "vrste": {k: int(v) for k, v in df["event"].value_counts().items()},
        "test_parovi": len(tp),
        "test_kupci": len(test_kupci),
        "test_ponovljeni_posto": 100 * ponovljeni / len(tp),
        "test_kupci_malo_posto": 100 * float((test_kupci.map(n_kupac).fillna(0) < PRAG).mean()),
        "test_proizvodi_novi_posto": 100 * float((~test_proizvodi.isin(n_proizvod.index)).mean()),
    }
    return s, df


def metapodaci(kljuc, mapa):
    """Udio zapisa o proizvodima koji imaju pojedino polje."""
    if kljuc == "amazon" and (mapa / "meta_Video_Games.jsonl").exists():
        ukupno = 0
        broj = {"naslov": 0, "opis": 0, "cijena": 0, "slika": 0}
        with open(mapa / "meta_Video_Games.jsonl", encoding="utf-8") as f:
            for redak in f:
                m = json.loads(redak)
                ukupno += 1
                broj["naslov"] += bool(m.get("title"))
                broj["opis"] += bool(m.get("description"))
                broj["cijena"] += m.get("price") not in (None, "", "None")
                broj["slika"] += bool(m.get("images"))
        return {k: 100 * v / ukupno for k, v in broj.items()}
    if kljuc == "hm" and (mapa / "articles.csv").exists():
        a = pd.read_csv(mapa / "articles.csv")
        out = {"opis": 100 * float(a["detail_desc"].notna().mean()),
               "kategorija": 100 * float(a["product_type_name"].notna().mean())}
        if (mapa / "customers.csv").exists():
            out["dob kupca"] = 100 * float(pd.read_csv(mapa / "customers.csv")["age"].notna().mean())
        return out
    return {}


# ---------- izlaz ----------

def grafovi(kljuc, df, izlaz):
    fig, os_ = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, stupac, naslov in [(os_[0], "user", "kupaca"), (os_[1], "item", "proizvoda")]:
        raspodjela = df.groupby(stupac, observed=True).size().value_counts().sort_index()
        ax.loglog(raspodjela.index, raspodjela.values, ".", markersize=3)
        ax.set_xlabel("broj interakcija")
        ax.set_ylabel(f"broj {naslov}")
    fig.tight_layout()
    fig.savefig(izlaz / f"{kljuc}_raspodjele.pdf")
    plt.close(fig)


def broj(x, dec=0):
    """Hrvatski zapis broja za LaTeX: decimalni zarez, a razmak izmedju skupina od tri
    znamenke tek od 10 000 (Hrvatski pravopis, Bjelina): 1657, ali 17 882."""
    cijeli, _, decimale = f"{x:,.{dec}f}".partition(".")
    if len(cijeli.lstrip("-")) == 5:   # "1,657"
        cijeli = cijeli.replace(",", "")
    return cijeli.replace(",", "\\,") + (f"{{,}}{decimale}" if decimale else "")


def znanstveni(x, dec=2):
    """Zapis s potencijom za vrlo male vrijednosti: 6,48 * 10^-4."""
    m, _, e = f"{x:.{dec}e}".partition("e")
    return f"${m.replace('.', '{,}')}\\cdot 10^{{{int(e)}}}$"


def metrika(x, dec=4):
    """Vrijednost metrike: tocna nula je 0, a pozitivna vrijednost koja bi se zaokruzila na nulu
    pise se potencijom, da se te dvije ne pomijesaju."""
    if x == 0:
        return "0"
    return znanstveni(x, 1) if round(x, dec) == 0 else broj(x, dec)


def latex(rezultati, izlaz):
    redci = [
        ("Događaji", lambda s: broj(s["dogadaji"])),
        ("Kupci", lambda s: broj(s["kupci"])),
        ("Proizvodi", lambda s: broj(s["proizvodi"])),
        ("Različiti parovi", lambda s: broj(s["parovi"])),
        ("Gustoća matrice (\\%)", lambda s: znanstveni(s["gustoca_posto"])),
        ("Medijan po kupcu", lambda s: broj(s["medijan_po_kupcu"])),
        ("Medijan po proizvodu", lambda s: broj(s["medijan_po_proizvodu"])),
        ("Kupci s $<5$ događaja (\\%)", lambda s: broj(s["kupci_ispod_praga_posto"], 1)),
        ("Učenje nakon filtra: događaji", lambda s: broj(s["filtar_dogadaji"])),
        ("Učenje nakon filtra: kupci", lambda s: broj(s["filtar_kupci"])),
        ("Učenje nakon filtra: proizvodi", lambda s: broj(s["filtar_proizvodi"])),
        ("Testno razdoblje (dani)", lambda s: broj(s["test_dana"])),
        ("Testni parovi", lambda s: broj(s["test_parovi"])),
        ("Testni kupci", lambda s: broj(s["test_kupci"])),
        ("Ponovljeni parovi u testu (\\%)", lambda s: broj(s["test_ponovljeni_posto"], 1)),
        ("Testni kupci s $<5$ događaja (\\%)", lambda s: broj(s["test_kupci_malo_posto"], 1)),
        ("Novi proizvodi u testu (\\%)", lambda s: broj(s["test_proizvodi_novi_posto"], 1)),
    ]
    t = ["\\begin{table}[ht]", "\\centering\\small",
         "\\caption[Statistike skupova nakon obrade]{Statistike skupova nakon obrade (filtar: najmanje 5 događaja po kupcu i proizvodu)}",
         "\\label{tab:statistike}", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{l" + "r" * len(SKUPOVI) + "}", "\\toprule",
         " & " + " & ".join(v[0] for v in SKUPOVI.values()) + " \\\\", "\\midrule"]
    for ime, f in redci:
        t.append(ime + " & " + " & ".join(
            f(rezultati[k]) if k in rezultati else "--" for k in SKUPOVI) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    nedostaju = [v[0] for k, v in SKUPOVI.items() if k not in rezultati]
    if nedostaju:
        t.append("\\dopuniti{obraditi skupove: " + ", ".join(nedostaju) + "}")
    for k, s in rezultati.items():
        ime = SKUPOVI[k][0]
        if s["metapodaci"]:
            popis = ", ".join(f"{n} {broj(v, 1)}\\,\\%" for n, v in s["metapodaci"].items())
            t.append(f"\n\\noindent Popunjenost metapodataka za skup {ime}: {popis}.")
        t += ["\\begin{figure}[ht]", "\\centering",
              f"\\includegraphics[width=\\textwidth]{{generirano/{k}_raspodjele.pdf}}",
              f"\\caption[Raspodjela broja interakcija, {ime}]{{Raspodjela broja interakcija po kupcu i po proizvodu, {ime} (logaritamske osi)}}",
              "\\end{figure}"]
    (izlaz / "statistike.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


def main():
    korijen = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--podaci", type=Path, default=korijen / "podaci")
    p.add_argument("--izlaz", type=Path, default=korijen / "generirano")
    a = p.parse_args()
    a.izlaz.mkdir(parents=True, exist_ok=True)
    rezultati = {}
    for kljuc, (ime, datoteka, ucitaj) in SKUPOVI.items():
        mapa = a.podaci / kljuc
        if not (mapa / datoteka).exists():
            print(f"preskacem {kljuc}: nema {mapa / datoteka}")
            continue
        print(f"obradjujem {kljuc} ...")
        s, df = statistike(ucitaj(mapa), TEST_DANA[kljuc])
        s["metapodaci"] = metapodaci(kljuc, mapa)
        grafovi(kljuc, df, a.izlaz)
        rezultati[kljuc] = s
        print(json.dumps(s, indent=2))
    (a.izlaz / "statistike.json").write_text(json.dumps(rezultati, indent=2), encoding="utf-8")
    latex(rezultati, a.izlaz)


if __name__ == "__main__":
    main()
