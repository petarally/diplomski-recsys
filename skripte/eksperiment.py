#!/usr/bin/env python3
"""Podesavanje hiperparametara na validaciji i vrednovanje na testu.

Primjer (iz korijena projekta, u okruzenju `diplomski`):
  python skripte/eksperiment.py --skup amazon --modeli popularnost ponovljene puresvd als ease --pokusaji 20

Za svaki model: nasumicno pretrazivanje s jednakim proracunom pokusaja, kriterij NDCG@12
na validacijskom razdoblju; najbolji se model ponovno uci na ucenju + validaciji i vrednuje
na testu. Rezultati idu u rezultati/<skup>/<model>.json, preporuke i metrike po kupcu u .npz.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from preporuke import podaci
from preporuke.metrike import ocijeni, preporuci
from preporuke.modeli import MODELI

REZULTATI = podaci.KORIJEN / "rezultati"


def konfiguracije(cls, broj, sjeme):
    """Do `broj` razlicitih nasumicnih konfiguracija (manje ako je prostor manji)."""
    rng = np.random.default_rng(sjeme)
    vidjene, izlaz = set(), []
    for _ in range(broj * 50):
        hp = cls.uzorak(rng)
        kljuc = json.dumps(hp, sort_keys=True)
        if kljuc not in vidjene:
            vidjene.add(kljuc)
            izlaz.append(hp)
        if len(izlaz) == broj:
            break
    return izlaz


def pokreni(skup, ime, broj, sjeme):
    cls = MODELI[ime]
    val = podaci.faza(skup, "val")
    pokusaji = []
    for hp in konfiguracije(cls, broj, sjeme):
        t0 = time.perf_counter()
        m = cls(**hp).fit(val)
        t_uc = time.perf_counter() - t0
        rez, _ = ocijeni(preporuci(m, val), val)
        pokusaji.append({"hp": hp, "val": rez["sve"], "vrijeme_ucenja_s": t_uc})
        print(f"  {ime} {hp} NDCG@12={rez['sve']['ndcg@12']:.5f} ({t_uc:.1f} s)", flush=True)
        del m
        torch.cuda.empty_cache()
    najbolji = max(pokusaji, key=lambda p: p["val"]["ndcg@12"])

    test = podaci.faza(skup, "test")
    t0 = time.perf_counter()
    m = cls(**najbolji["hp"]).fit(test)
    t_uc = time.perf_counter() - t0
    prep = preporuci(m, test)
    rez, po_kupcu = ocijeni(prep, test)
    del m
    torch.cuda.empty_cache()

    mapa = REZULTATI / skup
    mapa.mkdir(parents=True, exist_ok=True)
    (mapa / f"{ime}.json").write_text(json.dumps({
        "model": cls.ime, "hp": najbolji["hp"], "test": rez, "vrijeme_ucenja_s": t_uc,
        "pokusaji": pokusaji,
    }, indent=2), encoding="utf-8")
    np.savez_compressed(mapa / f"{ime}.npz", kupci=test.eval_kupci, preporuke=prep, **po_kupcu)
    print(f"{ime}: najbolji {najbolji['hp']}, test NDCG@12={rez['sve']['ndcg@12']:.5f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skup", required=True, choices=list(podaci.RAZDOBLJE))
    p.add_argument("--modeli", nargs="+", default=list(MODELI), choices=list(MODELI))
    p.add_argument("--pokusaji", type=int, default=20)
    p.add_argument("--sjeme", type=int, default=0)
    p.add_argument("--preskoci-gotove", action="store_true",
                   help="preskoci modele za koje vec postoji rezultati/<skup>/<model>.json (nastavak nakon prekida)")
    a = p.parse_args()
    for ime in a.modeli:
        if a.preskoci_gotove and (REZULTATI / a.skup / f"{ime}.json").exists():
            print(f"== {a.skup} / {ime}: vec gotov, preskacem", flush=True)
            continue
        print(f"== {a.skup} / {ime}", flush=True)
        pokreni(a.skup, ime, a.pokusaji, a.sjeme)


if __name__ == "__main__":
    main()
