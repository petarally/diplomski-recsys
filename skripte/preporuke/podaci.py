"""Priprema skupova za modele: kodiranje, kronoloska podjela, tezine i testni parovi.

Skup se jednom ucita skriptom obrada_skupova.py i spremi kodiran u podaci/obradjeno/,
a zatim se iz njega grade dvije faze:
  val:  ucenje do T_val, vrednovanje na (T_val, T_test]
  test: ucenje do T_test (ucenje + validacija), vrednovanje na (T_test, kraj]
"""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import obrada_skupova as ob  # noqa: E402

KORIJEN = Path(__file__).resolve().parents[2]
PODACI = KORIJEN / "podaci"
PREDMEMORIJA = PODACI / "obradjeno"

DAN = 24 * 3600
RAZDOBLJE = ob.TEST_DANA     # duljina testnog i validacijskog razdoblja u danima
# Zbog velicine se H&M koristi samo zadnjih 6 mjeseci (183 dana) do kraja skupa.
PODSKUP_DANA = {"hm": 183}
PRAG = ob.PRAG               # "malo interakcija": manje od PRAG u skupu za ucenje

# Tezina vrste dogadaja (beta_e u izrazu eq:tezina).
# Vrijednosti za RetailRocket su privremene: dogovoriti s mentorom.
BETA = {"recenzija": 1.0, "kupnja": 1.0, "view": 1.0, "addtocart": 3.0, "transaction": 5.0}
# Dogadaji koji u razdoblju vrednovanja cine skup G_u.
# Za RetailRocket privremeno: dodavanje u kosaricu i kupnja.
CILJ = {"amazon": {"recenzija"}, "hm": {"kupnja"}, "retailrocket": {"addtocart", "transaction"}}
# Na Amazonu nema ponovljenih recenzija, pa se vec vidjeni proizvodi ne preporucuju.
IZBACI_VIDJENE = {"amazon": True, "hm": False, "retailrocket": False}


# ---------- ucitavanje i kodiranje ----------

def _ima_metapodatke(skup, ids):
    mapa = PODACI / skup
    imaju = set()
    if skup == "amazon":
        with open(mapa / "meta_Video_Games.jsonl", encoding="utf-8") as f:
            for redak in f:
                m = json.loads(redak)
                if m.get("title"):
                    imaju.add(m["parent_asin"])
    elif skup == "hm":
        imaju = set(pd.read_csv(mapa / "articles.csv", usecols=["article_id"], dtype=str)["article_id"])
    return np.array([p in imaju for p in ids], dtype=bool)


def ucitaj(skup):
    """Vraca (tablica u,i,t,e; opis) gdje su u,i,e cjelobrojni kodovi, a t sekunde."""
    PREDMEMORIJA.mkdir(parents=True, exist_ok=True)
    f_tab, f_opis = PREDMEMORIJA / f"{skup}.parquet", PREDMEMORIJA / f"{skup}.json"
    if f_tab.exists() and f_opis.exists():
        opis = json.loads(f_opis.read_text(encoding="utf-8"))
        opis["ima_meta"] = np.load(PREDMEMORIJA / f"{skup}_meta.npy")
        return pd.read_parquet(f_tab), opis

    _, _, ucitaj_fn = ob.SKUPOVI[skup]
    df = ucitaj_fn(PODACI / skup)
    if not (df["event"] == "kupnja").all():   # kao u obrada_skupova.statistike
        df = df.drop_duplicates(["user", "item", "time", "event"])
    u, kupci = pd.factorize(df["user"].astype(str))
    i, proizvodi = pd.factorize(df["item"].astype(str))
    e, dogadaji = pd.factorize(df["event"].astype(str))
    tab = pd.DataFrame({
        "u": u.astype(np.int32), "i": i.astype(np.int32),
        "t": df["time"].values.astype("datetime64[s]").astype(np.int64),
        "e": e.astype(np.int8),
    }).sort_values("t", kind="stable").reset_index(drop=True)
    tab.to_parquet(f_tab)
    pd.DataFrame({"id": np.asarray(kupci)}).to_parquet(PREDMEMORIJA / f"{skup}_kupci.parquet")
    pd.DataFrame({"id": np.asarray(proizvodi)}).to_parquet(PREDMEMORIJA / f"{skup}_proizvodi.parquet")
    ima_meta = _ima_metapodatke(skup, np.asarray(proizvodi))
    np.save(PREDMEMORIJA / f"{skup}_meta.npy", ima_meta)
    opis = {"n_kupaca": len(kupci), "n_proizvoda": len(proizvodi), "dogadaji": list(dogadaji)}
    f_opis.write_text(json.dumps(opis, indent=2), encoding="utf-8")
    opis["ima_meta"] = ima_meta
    return tab, opis


# ---------- metapodaci kao rijetke binarne znacajke ----------

NAJMANJE_ZA_ZNACAJKU = 5   # oznaka postaje znacajka ako se pojavljuje kod barem toliko entiteta


def _u_matricu(oznake, n):
    """oznake: lista (redak, oznaka). Vraca (csr n x F binarna, popis oznaka)."""
    if not oznake:
        return sp.csr_matrix((n, 0), dtype=np.float32), []
    d = pd.DataFrame(oznake, columns=["r", "o"]).drop_duplicates()
    broj = d["o"].value_counts()
    d = d[d["o"].map(broj) >= NAJMANJE_ZA_ZNACAJKU]
    kod, imena = pd.factorize(d["o"])
    m = sp.csr_matrix((np.ones(len(d), dtype=np.float32), (d["r"].values, kod)), shape=(n, len(imena)))
    return m, list(imena)


def znacajke_proizvoda(skup):
    """Metapodaci proizvoda (kategorije, trgovina, boja, odjel...) kao csr n_proizvoda x F."""
    f = PREDMEMORIJA / f"{skup}_znacajke_proizvoda.npz"
    if f.exists():
        return sp.load_npz(f).tocsr()
    ids = pd.read_parquet(PREDMEMORIJA / f"{skup}_proizvodi.parquet")["id"].tolist()
    red = {p: k for k, p in enumerate(ids)}
    oznake = []
    if skup == "amazon":
        with open(PODACI / "amazon" / "meta_Video_Games.jsonl", encoding="utf-8") as dat:
            for redak in dat:
                m = json.loads(redak)
                k = red.get(m["parent_asin"])
                if k is None:
                    continue
                if m.get("main_category"):
                    oznake.append((k, "glavna:" + m["main_category"]))
                if m.get("store"):
                    oznake.append((k, "trgovina:" + m["store"]))
                for c in m.get("categories") or []:
                    oznake.append((k, "kategorija:" + c))
    elif skup == "hm":
        stupci = ["product_type_name", "product_group_name", "graphical_appearance_name",
                  "colour_group_name", "perceived_colour_master_name", "department_name",
                  "index_name", "section_name", "garment_group_name"]
        a = pd.read_csv(PODACI / "hm" / "articles.csv", dtype={"article_id": str}, usecols=["article_id"] + stupci)
        a = a[a["article_id"].isin(red)]
        r = a["article_id"].map(red).values
        for s in stupci:
            oznake += list(zip(r, s + ":" + a[s].astype(str)))
    m, _ = _u_matricu(oznake, len(ids))
    sp.save_npz(f, m)
    return m


def znacajke_kupaca(skup):
    """Metapodaci kupaca kao csr n_kupaca x F (samo H&M ima podatke o kupcima)."""
    f = PREDMEMORIJA / f"{skup}_znacajke_kupaca.npz"
    if f.exists():
        return sp.load_npz(f).tocsr()
    ids = pd.read_parquet(PREDMEMORIJA / f"{skup}_kupci.parquet")["id"]
    oznake = []
    if skup == "hm":
        c = pd.read_csv(PODACI / "hm" / "customers.csv")
        c = c.set_index("customer_id").reindex(ids.values)
        r = np.arange(len(ids))
        dob = c["age"]
        ima = dob.notna().values
        oznake += list(zip(r[ima], "dob:" + (dob[ima] // 5 * 5).astype(int).astype(str)))
        for s in ["club_member_status", "fashion_news_frequency", "FN", "Active"]:
            v = c[s]
            ima = v.notna().values
            oznake += list(zip(r[ima], s + ":" + v[ima].astype(str)))
    m, _ = _u_matricu(oznake, len(ids))
    sp.save_npz(f, m)
    return m


# ---------- faza (val ili test) ----------

@dataclass
class Faza:
    skup: str
    naziv: str
    T: int                      # kraj ucenja (sekunde)
    n_kupaca: int
    n_proizvoda: int
    dogadaji: list
    ucenje: pd.DataFrame        # dogadaji s t <= T
    kandidati: np.ndarray       # bool po proizvodu
    istina: sp.csr_matrix       # kupci x proizvodi, 1 za par u razdoblju vrednovanja
    eval_kupci: np.ndarray
    izbaci_vidjene: bool
    _pm: dict = field(default_factory=dict, repr=False)

    def _beta(self):
        return np.array([BETA[d] for d in self.dogadaji], dtype=np.float64)

    def matrica(self, h=None):
        """Tezine w_ui = sum beta_e * 2^(-(T-t)/h); h u danima, None znaci bez zaboravljanja."""
        if ("m", h) not in self._pm:
            d = self.ucenje
            w = self._beta()[d["e"].values]
            if h is not None:
                w = w * np.exp2(-(self.T - d["t"].values) / (h * DAN))
            m = sp.csr_matrix((w.astype(np.float32), (d["u"].values, d["i"].values)),
                              shape=(self.n_kupaca, self.n_proizvoda))
            m.sum_duplicates()
            self._pm[("m", h)] = m
        return self._pm[("m", h)]

    def vidjeni(self):
        if "vidjeni" not in self._pm:
            m = self.matrica(None).copy()
            m.data[:] = 1
            self._pm["vidjeni"] = m
        return self._pm["vidjeni"]

    def broj_kupca(self):
        return np.bincount(self.ucenje["u"].values, minlength=self.n_kupaca)

    def broj_proizvoda(self):
        return np.bincount(self.ucenje["i"].values, minlength=self.n_proizvoda)

    def popularnost(self, dana=None):
        """Broj ciljnih dogadaja po proizvodu u zadnjih `dana` dana ucenja (None: cijelo ucenje)."""
        kljuc = ("pop", dana)
        if kljuc not in self._pm:
            d = self.ucenje
            cilj = [k for k, ime in enumerate(self.dogadaji) if ime in CILJ[self.skup]]
            maska = d["e"].isin(cilj).values
            if dana is not None:
                maska &= d["t"].values > self.T - dana * DAN
            self._pm[kljuc] = np.bincount(d["i"].values[maska], minlength=self.n_proizvoda)
        return self._pm[kljuc]

    def filtar(self, k=PRAG):
        """Ponavlja uklanjanje dok svaki kupac i proizvod nemaju barem k dogadaja.
        Vraca bool maske kupaca i proizvoda koji ostaju (kao obrada_skupova.filtriraj)."""
        if "filtar" not in self._pm:
            u, i = self.ucenje["u"].values, self.ucenje["i"].values
            ostaje = np.ones(len(u), dtype=bool)
            while True:
                bu = np.bincount(u[ostaje], minlength=self.n_kupaca)
                bi = np.bincount(i[ostaje], minlength=self.n_proizvoda)
                dobri = ostaje & (bu[u] >= k) & (bi[i] >= k)
                if (dobri == ostaje).all():
                    break
                ostaje = dobri
            self._pm["filtar"] = (np.bincount(u[ostaje], minlength=self.n_kupaca) > 0,
                                  np.bincount(i[ostaje], minlength=self.n_proizvoda) > 0)
        return self._pm["filtar"]


_FAZE = {}


def faza(skup, naziv):
    if (skup, naziv) in _FAZE:
        return _FAZE[(skup, naziv)]
    tab, opis = ucitaj(skup)
    r = RAZDOBLJE[skup] * DAN
    kraj = int(tab["t"].max())
    if skup in PODSKUP_DANA:
        tab = tab[tab["t"] > kraj - PODSKUP_DANA[skup] * DAN]
    t_test = kraj - r
    T, gornja = (t_test, kraj) if naziv == "test" else (t_test - r, t_test)

    ucenje = tab[tab["t"] <= T]
    prozor = tab[(tab["t"] > T) & (tab["t"] <= gornja)]
    n_p = opis["n_proizvoda"]
    u_ucenju = np.zeros(n_p, dtype=bool)
    u_ucenju[ucenje["i"].unique()] = True
    u_prozoru = np.zeros(n_p, dtype=bool)
    u_prozoru[prozor["i"].unique()] = True
    # Kandidati: proizvodi iz ucenja i novi proizvodi iz razdoblja vrednovanja koji imaju metapodatke.
    kandidati = u_ucenju | (u_prozoru & opis["ima_meta"])

    cilj = [k for k, ime in enumerate(opis["dogadaji"]) if ime in CILJ[skup]]
    p = prozor[prozor["e"].isin(cilj).values & kandidati[prozor["i"].values]]
    p = p[["u", "i"]].drop_duplicates()
    istina = sp.csr_matrix((np.ones(len(p), dtype=np.float32), (p["u"].values, p["i"].values)),
                           shape=(opis["n_kupaca"], n_p))
    f = Faza(skup=skup, naziv=naziv, T=T, n_kupaca=opis["n_kupaca"], n_proizvoda=n_p,
             dogadaji=opis["dogadaji"], ucenje=ucenje.reset_index(drop=True), kandidati=kandidati,
             istina=istina, eval_kupci=np.unique(p["u"].values).astype(np.int64),
             izbaci_vidjene=IZBACI_VIDJENE[skup])
    _FAZE[(skup, naziv)] = f
    return f
