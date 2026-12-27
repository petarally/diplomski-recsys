#!/usr/bin/env python3
"""Mjerenje ucinkovitosti modela s najboljim hiperparametrima (iz rezultati/<skup>/<model>.json).

  python skripte/ucinkovitost.py --skup hm --modeli puresvd als ease lightgcn lightfm twotower

Za svaki model:
  - vrijeme ucenja (na fazi test, s najboljim hiperparametrima),
  - latencija jednog upita (p50, p95): ocjena svih kandidata i top-12, ukljucujuci izracun
    vektora kupca iz povijesti; zato je i "osvjezavanje" nakon nove interakcije jednako latenciji,
  - za modele s vektorima: latencija s HNSW indeksom (FAISS, unutarnji produkt) i preklapanje
    njegove top-12 liste s tocnom,
  - velicina modela (tenzori i parametri, bez podataka o interakcijama) i HNSW indeksa.
Rezultat: rezultati/<skup>/ucinkovitost.json i generirano/ucinkovitost_<skup>.tex
"""
import argparse
import json
import time

import torch  # prije pandasa (Windows)
import faiss
import numpy as np
import scipy.sparse as sp

from preporuke import podaci
from preporuke.metrike import UREDJAJ
from preporuke.modeli import (MODELI, EASE, ImplicitniALS, LightFM, LightGCN, PureSVD, TwoTower,
                              _als_strana, _gusto, _nadopuni)
from obrada_skupova import SKUPOVI, broj

K = 12
UPITA = 1000


def velicina(model):
    """Bajtovi tenzora, parametara i numpy polja modela (bez rijetkih matrica s podacima)."""
    ukupno, vidjeni = 0, set()
    for v in vars(model).values():
        if isinstance(v, torch.nn.Module):
            for p in v.parameters():
                if id(p) not in vidjeni:
                    vidjeni.add(id(p))
                    ukupno += p.numel() * p.element_size()
        elif isinstance(v, torch.Tensor) and id(v) not in vidjeni:
            vidjeni.add(id(v))
            ukupno += v.numel() * v.element_size()
        elif isinstance(v, np.ndarray) and v.dtype.kind == "f":
            ukupno += v.nbytes
    return ukupno


def vektori(model, kupac):
    """Vektor kupca (1, d) i matrica vektora proizvoda (n, d) za modele s unutarnjim produktom; inace None."""
    k = np.array([kupac])
    if isinstance(model, TwoTower):
        kt = torch.as_tensor(k, device=UREDJAJ)
        u = model.T_k(model._ulaz_kupca(kt, torch.as_tensor(model.pov[k], device=UREDJAJ).long(),
                                         torch.as_tensor(model.pov_tez[k], device=UREDJAJ)))
        return u, model.V
    if isinstance(model, LightFM):
        # pomak b_i ugradjuje se kao dodatna dimenzija: [u, 1] . [v, b]
        x = model.W[k]
        red = model.red_kupca[k]
        if red[0] >= 0:
            u = model.Uf[torch.as_tensor(red, device=UREDJAJ)]
        else:
            u = (_gusto(x) @ model.V) / max(float(x.sum()), 1e-6)
            if model.Km.shape[1] and model.Km[k].nnz:            # kao u LightFM.ocjene
                idx = _nadopuni(model.Km[k], -1)
                idx = np.where(idx >= 0, idx + model.n_kf, model.n_fk)
                u = u + model.EK(torch.as_tensor(idx, device=UREDJAJ)).sum(1)
        return torch.cat([u, torch.ones((1, 1), device=UREDJAJ)], 1), torch.cat([model.V, model.b[:, None]], 1)
    if isinstance(model, (PureSVD, ImplicitniALS, LightGCN)):
        x = model.WJ[k]
        if isinstance(model, PureSVD):
            u, P = _gusto(x) @ model.V, model.V
        elif isinstance(model, ImplicitniALS):
            u, P = _als_strana(x, model.Y, model.hp["alfa"], model.hp["lam"]), model.Y
        else:
            red = model.red_kupca[k]
            u = model.Eu[torch.as_tensor(red, device=UREDJAJ)] if red[0] >= 0 else _gusto(x) @ model.Ei
            P = model.Ei
        return u, P   # P je nad proizvodima J; indeksi se preslikavaju preko model.J
    return None


def mjeri(skup, ime):
    j = json.loads((podaci.KORIJEN / "rezultati" / skup / f"{ime}.json").read_text(encoding="utf-8"))
    f = podaci.faza(skup, "test")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m = MODELI[ime](**j["hp"]).fit(f)
    torch.cuda.synchronize()
    t_uc = time.perf_counter() - t0
    rng = np.random.default_rng(0)
    # upiti: kupci s poviješću (za njih se racuna vektor), redom jedan po jedan
    s_pov = f.eval_kupci[f.vidjeni()[f.eval_kupci].getnnz(axis=1) > 0]
    upiti = rng.choice(s_pov, size=min(UPITA, len(s_pov)), replace=False)
    nisu = torch.tensor(~f.kandidati, device=UREDJAJ)
    lat, tocno = [], []
    with torch.no_grad():
        for u in upiti[:20]:                     # zagrijavanje
            m.ocjene(np.array([u]))
        for u in upiti:
            torch.cuda.synchronize()
            t = time.perf_counter()
            oc = m.ocjene(np.array([u]))
            oc[:, nisu] = -torch.inf
            top = oc.topk(K, dim=1).indices.cpu().numpy()[0]
            lat.append(time.perf_counter() - t)
            tocno.append(top)
    rez = {"model": MODELI[ime].ime, "vrijeme_ucenja_s": t_uc, "latencija_p50_ms": 1e3 * float(np.median(lat)),
           "latencija_p95_ms": 1e3 * float(np.percentile(lat, 95)), "velicina_mb": velicina(m) / 2**20}

    v = vektori(m, int(upiti[0])) if not isinstance(m, EASE) else None
    if v is not None:
        with torch.no_grad():
            _, P = v
            # u indeksu su kandidati za koje model ima vektor
            if P.shape[0] == f.n_proizvoda:                     # vektori za sve proizvode
                mapa = np.flatnonzero(f.kandidati & m.ima_p.cpu().numpy())
                P = P[torch.as_tensor(mapa, device=UREDJAJ)]
            else:                                              # vektori nad proizvodima J
                sel = np.flatnonzero(f.kandidati[m.J])
                mapa = m.J[sel]
                P = P[torch.as_tensor(sel, device=UREDJAJ)]
            Pn = np.ascontiguousarray(P.float().cpu().numpy())
        t0 = time.perf_counter()
        indeks = faiss.IndexHNSWFlat(Pn.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        indeks.hnsw.efConstruction = 200
        indeks.add(Pn)
        t_indeks = time.perf_counter() - t0
        indeks.hnsw.efSearch = 128
        lat_a, prekl = [], []
        with torch.no_grad():
            for u, ref in zip(upiti, tocno):
                t = time.perf_counter()
                uv, _ = vektori(m, int(u))
                q = np.ascontiguousarray(uv.float().cpu().numpy())
                _, I = indeks.search(q, K)
                lat_a.append(time.perf_counter() - t)
                prekl.append(len(set(mapa[I[0]]) & set(ref)) / K)
        rez.update({"hnsw_izgradnja_s": t_indeks, "hnsw_p50_ms": 1e3 * float(np.median(lat_a)),
                    "hnsw_p95_ms": 1e3 * float(np.percentile(lat_a, 95)),
                    "hnsw_preklapanje_top12": float(np.mean(prekl)),
                    "hnsw_velicina_mb": len(faiss.serialize_index(indeks)) / 2**20})
    del m
    torch.cuda.empty_cache()
    print(ime, json.dumps(rez), flush=True)
    return rez


def latex(skup, rez):
    ime = SKUPOVI[skup][0]
    t = ["\\begin{table}[ht]", "\\centering\\small",
         f"\\caption[Učinkovitost modela, {ime}]{{Učinkovitost modela, {ime}: vrijeme učenja, latencija jednog upita (ms, p50 / p95; "
         f"točno rangiranje svih kandidata na grafičkoj kartici i HNSW na procesoru), veličina modela "
         f"i preklapanje HNSW liste s točnom top-12 listom}}",
         f"\\label{{tab:ucinkovitost_{skup}}}",
         "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lcccccc}", "\\toprule",
         "Model & učenje (s) & točno (ms) & HNSW (ms) & model (MB) & indeks (MB) & preklapanje \\\\", "\\midrule"]
    for r in rez.values():
        h = "hnsw_p50_ms" in r
        t.append(" & ".join([
            r["model"], broj(r["vrijeme_ucenja_s"], 0),
            f"{broj(r['latencija_p50_ms'], 1)} / {broj(r['latencija_p95_ms'], 1)}",
            f"{broj(r['hnsw_p50_ms'], 2)} / {broj(r['hnsw_p95_ms'], 2)}" if h else "--",
            broj(r["velicina_mb"], 0), broj(r["hnsw_velicina_mb"], 0) if h else "--",
            broj(r["hnsw_preklapanje_top12"], 2) if h else "--"]) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (podaci.KORIJEN / "generirano" / f"ucinkovitost_{skup}.tex").write_text("\n".join(t) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skup", required=True)
    p.add_argument("--modeli", nargs="+", default=["popularnost", "puresvd", "als", "ease", "lightgcn",
                                                    "sadrzajni", "lightfm", "twotower"])
    a = p.parse_args()
    izlaz = podaci.KORIJEN / "rezultati" / a.skup / "ucinkovitost.json"
    rez = json.loads(izlaz.read_text(encoding="utf-8")) if izlaz.exists() else {}
    for ime in a.modeli:
        if (podaci.KORIJEN / "rezultati" / a.skup / f"{ime}.json").exists():
            rez[ime] = mjeri(a.skup, ime)
            izlaz.write_text(json.dumps(rez, indent=2), encoding="utf-8")
    latex(a.skup, rez)


if __name__ == "__main__":
    main()
