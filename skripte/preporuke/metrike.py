"""Rangiranje kandidata, metrike (Recall, NDCG, MAP), segmenti i bootstrap intervali."""
import numpy as np
import torch

from .podaci import PRAG

KS = (12, 50)
UREDJAJ = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preporuci(model, faza, k=max(KS), grupa=None):
    """Top-k proizvoda za svakog kupca iz faza.eval_kupci (redoslijed kao u eval_kupci).
    Rangira se cijeli skup kandidata, bez uzorkovanja negativa."""
    if grupa is None:   # matrica ocjena grupe ~1 GB, da stane uz model na kartici od 8 GB
        grupa = max(64, min(2048, int(2.5e8 // faza.n_proizvoda)))
    nisu_kandidati = torch.tensor(~faza.kandidati, device=UREDJAJ)
    vidjeni = faza.vidjeni() if faza.izbaci_vidjene else None
    kupci = faza.eval_kupci
    izlaz = np.empty((len(kupci), k), dtype=np.int32)
    with torch.no_grad():
        for s in range(0, len(kupci), grupa):
            kb = kupci[s:s + grupa]
            oc = model.ocjene(kb)
            oc[:, nisu_kandidati] = -torch.inf
            if vidjeni is not None:
                v = vidjeni[kb].tocoo()
                oc[torch.as_tensor(v.row, device=UREDJAJ), torch.as_tensor(v.col, device=UREDJAJ)] = -torch.inf
            izlaz[s:s + len(kb)] = oc.topk(k, dim=1).indices.cpu().numpy()
    return izlaz


def _po_kupcu(pog, g, K):
    """pog: bool (n, >=K) pogoci po mjestu; g: velicina G_u. Vraca recall, ndcg, map po kupcu."""
    h = pog[:, :K].astype(np.float64)
    rang = np.arange(1, K + 1)
    pop = 1 / np.log2(rang + 1)
    gk = np.minimum(g, K)
    recall = h.sum(1) / g
    ndcg = (h * pop).sum(1) / np.cumsum(pop)[gk - 1]
    # MAP@K kao na natjecanju H&M: zbroj preciznosti na mjestima pogodaka podijeljen s min(|G_u|, K)
    ap = (np.cumsum(h, 1) / rang * h).sum(1) / gk
    return {f"recall@{K}": recall, f"ndcg@{K}": ndcg, f"map@{K}": ap}


def ocijeni(prep, faza):
    """Vraca (sazetak po segmentima, metrike po kupcu za cijeli skup).

    Segmenti: sve; ponovljene i nove kupnje (G_u ogranicen na proizvode koje je kupac
    imao, odnosno nije imao u ucenju); kupci s < PRAG dogadaja u ucenju; proizvodi s < PRAG
    dogadaja u ucenju (G_u ogranicen na njih). Kupac ulazi u segment ako mu G_u nije prazan."""
    kupci = faza.eval_kupci
    n, n_p = len(kupci), faza.n_proizvoda
    ist = faza.istina[kupci].tocoo()
    red, stup = ist.row.astype(np.int64), ist.col.astype(np.int64)
    kljuc_ist = red * n_p + stup
    kljuc_prep = np.arange(n, dtype=np.int64)[:, None] * n_p + prep

    ponovljen = np.asarray(faza.vidjeni()[kupci[red], stup]).ravel() > 0
    parovi = {
        "sve": np.ones(len(red), dtype=bool),
        "ponovljene": ponovljen,
        "nove": ~ponovljen,
        "proizvodi_malo": faza.broj_proizvoda()[stup] < PRAG,
    }
    kupci_malo = faza.broj_kupca()[kupci] < PRAG

    sazetak, po_kupcu = {}, None
    for seg, maska in parovi.items():
        pog = np.isin(kljuc_prep, kljuc_ist[maska])
        g = np.bincount(red[maska], minlength=n)
        segmenti = [(seg, g > 0)]
        if seg == "sve":
            segmenti.append(("kupci_malo", (g > 0) & kupci_malo))
        for ime, kv in segmenti:
            m = {}
            for K in KS:
                m.update(_po_kupcu(pog[kv], g[kv], K))
            sazetak[ime] = {"kupaca": int(kv.sum()), **{k: float(v.mean()) if len(v) else None
                                                        for k, v in m.items()}}
            if ime == "sve":
                po_kupcu = m
    return sazetak, po_kupcu


def bootstrap(a, b, ponavljanja=1000, sjeme=0):
    """Razlika prosjeka a - b (parovi po kupcu) i 95 % bootstrap interval."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(sjeme)
    prosjeci = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(ponavljanja)])
    return float(d.mean()), float(np.percentile(prosjeci, 2.5)), float(np.percentile(prosjeci, 97.5))
