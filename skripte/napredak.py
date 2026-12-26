#!/usr/bin/env python3
"""Prikaz napretka racunanja u redovima cekanja (cita dnevnike u rezultati/).

  python skripte/napredak.py           # jednom
  python skripte/napredak.py --prati   # osvjezava svakih 30 s (prekid: Ctrl+C)

Postotak i preostalo vrijeme su procjene: svakom pokusaju dodijeljeno je procijenjeno trajanje.
"""
import argparse
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "rezultati"

# (naziv, dnevnik, [(model, broj pokusaja, minuta po pokusaju)])
POSLOVI = [
    ("RetailRocket: osnovni i kolaborativni", "retailrocket_dnevnik.txt",
     [("popularnost", 3, .1), ("ponovljene", 4, .1), ("puresvd", 20, .3), ("als", 20, .3), ("ease", 20, 8.5), ("lightgcn", 20, 1.5)]),
    ("H&M: slikovni vektori (CLIP)", "embeddinzi_hm_slika.txt", 75),
    ("Amazon: sadržajni model", "amazon_sadrzajni_dnevnik.txt", [("sadrzajni", 4, 1.5)]),
    ("H&M: osnovni i kolaborativni", "hm_dnevnik.txt",
     [("popularnost", 3, .5), ("ponovljene", 4, .5), ("puresvd", 20, 1), ("als", 20, 2), ("ease", 20, 3)]),
    ("H&M: LightGCN (ponovno, brže)", "hm_lightgcn_dnevnik.txt", [("lightgcn", 20, 15)]),
    ("H&M: sadržajni model", "hm_sadrzajni_dnevnik.txt", [("sadrzajni", 4, 2)]),
    ("Amazon: LightFM i two-tower", "amazon_lightfm_twotower_dnevnik.txt", [("lightfm", 20, 2), ("twotower", 20, 3)]),
    ("RetailRocket: LightFM i two-tower", "retailrocket_lightfm_twotower_dnevnik.txt", [("lightfm", 20, 2), ("twotower", 20, 2)]),
    ("H&M: LightFM i two-tower", "hm_lightfm_twotower_dnevnik.txt", [("lightfm", 20, 4), ("twotower", 20, 6)]),
    ("H&M: ablacija A0–A4", "hm_ablacija_dnevnik.txt", [(f"twotower_A{k}", 10, 6) for k in range(5)]),
    ("Učinkovitost: H&M", "ucinkovitost_hm.txt", 8 * 3),
    ("Učinkovitost: Amazon", "ucinkovitost_amazon.txt", 8 * 2),
    ("Učinkovitost: RetailRocket", "ucinkovitost_retailrocket.txt", 8 * 2),
]


def citaj(ime):
    p = R / ime
    if not p.exists():
        return None, None
    b = p.read_bytes()
    tekst = b.decode("utf-16", "replace") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else b.decode("utf-8", "replace")
    return tekst, datetime.fromtimestamp(p.stat().st_mtime)


# broj modela za mjerenje ucinkovitosti, ako nije 8 (RetailRocket nema sadrzajni model)
MODELA_UCINKOVITOST = {"ucinkovitost_retailrocket.txt": 7}
# redci koji pokazuju napredak; greska se javlja samo ako je zadnji Traceback noviji od njih
NAPREDAK = re.compile(r'^(==|\s+\S+ \{|\S+: najbolji|\S+ \{"model"|\s+\d+/\d+)', re.M)


def ima_gresku(tekst):
    """Dnevnici se nadopunjuju, pa stara greska ne smije ostati vidljiva nakon uspjesnog nastavka."""
    if not tekst or "Traceback" not in tekst:
        return False
    napredak = [m.start() for m in NAPREDAK.finditer(tekst)]
    return tekst.rfind("Traceback") > (napredak[-1] if napredak else -1)


def stanje(posao):
    """Vraca (gotovo minuta, ukupno minuta, opis, greska)."""
    naziv, dnevnik, plan = posao
    tekst, _ = citaj(dnevnik)
    greska = ima_gresku(tekst)
    if isinstance(plan, (int, float)):             # posao bez pokusaja
        ukupno = float(plan)
        if not tekst:
            return 0, ukupno, "čeka", greska
        if "vrsta" in dnevnik or "embeddinzi" in dnevnik:
            m = re.findall(r"^\s+(\d+)/(\d+)", tekst, re.M)
            if m:
                a, b = map(int, m[-1])
                return ukupno * a / b, ukupno, f"{a}/{b} slika", greska
            return 0, ukupno, "pokreće se", greska
        n = len(re.findall(r'^\S+ \{"model"', tekst, re.M))   # ucinkovitost: redak po modelu
        m = MODELA_UCINKOVITOST.get(dnevnik, 8)
        return ukupno * min(n, m) / m, ukupno, f"{min(n, m)}/{m} modela", greska
    gotovo = ukupno = 0
    opis = "čeka" if not tekst else ""
    for model, pokusaja, minuta in plan:
        ukupno += (pokusaja + 1) * minuta
        if not tekst:
            continue
        n = len(re.findall(rf"^  {re.escape(model)} \{{", tekst, re.M))
        kraj = re.search(rf"^{re.escape(model)}: najbolji", tekst, re.M) is not None
        gotovo += (min(n, pokusaja) + kraj) * minuta
        if n and not kraj:
            opis = f"{model} {n}/{pokusaja}"
    if tekst and not opis:
        opis = "gotovo" if gotovo >= ukupno - 1e-9 else "pokreće se"
    return gotovo, ukupno, opis, greska


def traka(udio, sirina=30):
    pun = int(round(udio * sirina))
    return "█" * pun + "░" * (sirina - pun)


def prikazi():
    redci, G, U = [], 0, 0
    for posao in POSLOVI:
        g, u, opis, greska = stanje(posao)
        G, U = G + g, U + u
        udio = g / u if u else 0
        # greska kod dovrsenog posla (npr. neuspjeli nastavak koji bi ga samo preskocio) nije bitna
        oznaka = "  GREŠKA, vidi dnevnik" if greska and udio < 1 - 1e-9 else ""
        redci.append(f"  {posao[0]:<36} {traka(udio)} {100 * udio:5.1f} %  {opis}{oznaka}")
    sad = datetime.now()
    preostalo = timedelta(minutes=U - G)
    zadnje = ""
    t, vrijeme = citaj("red_cekanja.txt")
    if t:
        zadnje = t.strip().splitlines()[-1]
    print(f"Napredak računanja   {sad:%d. %m. %H:%M}\n")
    print("\n".join(redci))
    print(f"\n  {'UKUPNO':<36} {traka(G / U)} {100 * G / U:5.1f} %")
    print(f"  procjena preostalog vremena: {preostalo.seconds // 3600 + preostalo.days * 24} h {preostalo.seconds % 3600 // 60} min"
          f"  (završetak oko {(sad + preostalo):%d. %m. %H:%M})")
    print(f"  zadnji zapis reda čekanja: {zadnje}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prati", action="store_true")
    a = p.parse_args()
    while True:
        if a.prati:
            os.system("cls" if os.name == "nt" else "clear")
        prikazi()
        if not a.prati:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
