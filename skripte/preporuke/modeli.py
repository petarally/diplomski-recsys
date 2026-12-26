"""Osnovni modeli i modeli faktorizacije: popularnost, ponovljene kupnje, PureSVD, implicitni ALS, EASE.

Svaki model ima:
  prostor      rjecnik hiperparametar -> funkcija(rng) koja vraca nasumicnu vrijednost
  fit(faza)    ucenje na faza.ucenje
  ocjene(kupci)  torch tenzor (len(kupci), n_proizvoda) na UREDJAJ; vece je bolje

Kolaborativni modeli uce se na podskupu nakon filtra (>= 5 dogadaja po kupcu i proizvodu),
ali ocjenjuju svakog kupca iz njegove cijele povijesti nad proizvodima koje model poznaje
(fold-in). Kupci bez takve povijesti dobivaju popularnost zadnjih REZERVA_DANA dana, a
proizvodi koje model ne poznaje dolaze iza poznatih, poredani po popularnosti.
"""
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.utils.extmath import randomized_svd

from .metrike import UREDJAJ

REZERVA_DANA = 30
NEPOZNATI = -1e4   # pomak ocjene za proizvode koje model ne poznaje


def _izbor(*vrijednosti):
    return lambda rng: vrijednosti[rng.integers(len(vrijednosti))]


def _log(a, b):
    return lambda rng: float(np.exp(rng.uniform(np.log(a), np.log(b))))


H = _izbor(7, 30, 90, None)   # vrijeme poluraspada u danima; None = bez zaboravljanja


def _pop(faza, dana):
    """Popularnost u zadnjih `dana` dana; jednaki se razdvajaju ukupnom popularnoscu (< 1)."""
    p = faza.popularnost(dana).astype(np.float64)
    sve = faza.popularnost(None).astype(np.float64)
    return torch.tensor(p + sve / (sve.max() + 1), dtype=torch.float32, device=UREDJAJ)


def _gusto(x):
    return torch.tensor(x.toarray(), dtype=torch.float32, device=UREDJAJ)


class Model:
    ime = ""
    prostor = {}

    def __init__(self, **hp):
        self.hp = hp

    @classmethod
    def uzorak(cls, rng):
        return {k: f(rng) for k, f in cls.prostor.items()}

    def fit(self, faza):
        self.faza = faza
        self.rezerva = _pop(faza, REZERVA_DANA)
        self._fit(faza)
        return self


class Popularnost(Model):
    ime = "Popularnost"
    prostor = {"dana": _izbor(7, 14, 30)}

    def _fit(self, faza):
        self.p = _pop(faza, self.hp["dana"])

    def ocjene(self, kupci):
        return self.p.expand(len(kupci), -1).clone()


class PonovljeneKupnje(Model):
    """Ranije kupljeni proizvodi po tezini w_ui, iza njih popularni."""
    ime = "Ponovljene kupnje"
    prostor = {"h": H}

    def _fit(self, faza):
        self.W = faza.matrica(self.hp["h"])
        self.p = self.rezerva / (self.rezerva.max() + 1)

    def ocjene(self, kupci):
        oc = self.p.expand(len(kupci), -1).clone()
        x = self.W[kupci].tocoo()
        r = torch.as_tensor(x.row, device=UREDJAJ, dtype=torch.long)
        c = torch.as_tensor(x.col, device=UREDJAJ, dtype=torch.long)
        oc[r, c] = 1 + torch.as_tensor(x.data, device=UREDJAJ)
        return oc


class Kolaborativni(Model):
    """Zajednicki dio: filtar, fold-in i rezerva za nepoznate kupce i proizvode."""

    def _fit(self, faza):
        kupci, proizvodi = faza.filtar()
        self.red_kupca = np.full(faza.n_kupaca, -1, dtype=np.int64)   # kupac -> redak u ucenju
        self.red_kupca[kupci] = np.arange(kupci.sum())
        self.J = np.flatnonzero(proizvodi)
        self.Jt = torch.as_tensor(self.J, device=UREDJAJ)
        self.WJ = faza.matrica(self.hp.get("h"))[:, self.J].tocsr()
        self.osnova = self.rezerva / (self.rezerva.max() + 1) + NEPOZNATI
        self._uci(self.WJ[kupci])

    def ocjene(self, kupci):
        X = self.WJ[kupci]
        poznati = np.flatnonzero(X.getnnz(axis=1) > 0)
        oc = self.rezerva.expand(len(kupci), -1).clone()
        if len(poznati):
            dio = self.osnova.expand(len(poznati), -1).clone()
            dio[:, self.Jt] = self._ocjene_J(X[poznati], np.asarray(kupci)[poznati])
            oc[torch.as_tensor(poznati, device=UREDJAJ)] = dio
        return oc


class PureSVD(Kolaborativni):
    ime = "PureSVD"
    prostor = {"d": _izbor(32, 64, 128, 256, 512), "h": H}

    def _uci(self, X):
        _, _, Vt = randomized_svd(X, self.hp["d"], random_state=0)
        self.V = torch.tensor(Vt.T, dtype=torch.float32, device=UREDJAJ)

    def _ocjene_J(self, X, kupci):
        return (_gusto(X) @ self.V) @ self.V.T


class EASE(Kolaborativni):
    ime = "EASE"
    prostor = {"lam": _log(10, 1e4), "h": H}

    def _uci(self, X):
        # G je simetricna i pozitivno definitna (lam > 0), pa je inverz preko Choleskyjevog
        # rastava u float32 oko 4 puta brzi od opceg inverza u float64.
        from scipy.linalg import lapack
        G = (X.T @ X).toarray().astype(np.float32)
        G[np.diag_indices_from(G)] += self.hp["lam"]
        c, info = lapack.spotrf(G, lower=1, overwrite_a=1)
        assert info == 0, f"Cholesky: info={info}"
        P, info = lapack.spotri(c, lower=1, overwrite_c=1)
        assert info == 0, f"inverz: info={info}"
        del G, c
        P = np.tril(P) + np.tril(P, -1).T      # spotri puni samo donji trokut
        B = P / -np.diag(P)
        np.fill_diagonal(B, 0)
        self.B = torch.tensor(B, dtype=torch.float32, device=UREDJAJ)

    def _ocjene_J(self, X, kupci):
        return _gusto(X) @ self.B


def _als_strana(R, Y, alfa, lam, budzet=1 << 19, najvise=2048):
    """Jedan korak ALS-a: za svaki redak r matrice R rjesava
    (Y'Y + Y' alfa*diag(w_r) Y + lam I) x_r = Y' (1 + alfa*w_r) p_r,
    gdje je p_r = 1 za proizvode s w_r > 0 (Hu, Koren i Volinsky, 2008).
    Redci se obradjuju u grupama slicne duljine kako bi nadopunjavanje bilo malo."""
    R = sp.csr_matrix(R)
    d = Y.shape[1]
    X = torch.zeros((R.shape[0], d), device=UREDJAJ)
    duljine = np.diff(R.indptr)
    redci = np.flatnonzero(duljine)
    redci = redci[np.argsort(duljine[redci], kind="stable")]
    A0 = Y.T @ Y + lam * torch.eye(d, device=UREDJAJ)
    s = 0
    while s < len(redci):
        L = int(duljine[redci[min(s + najvise, len(redci)) - 1]])
        b = max(1, min(najvise, budzet // max(L, 1)))
        rb = redci[s:s + b]
        L = int(duljine[rb].max())
        s += len(rb)
        pod = R[rb]
        # nadopunjene matrice indeksa i tezina (b, L)
        dulj = np.diff(pod.indptr)
        red_nnz = np.repeat(np.arange(len(rb)), dulj)
        poz = np.arange(pod.nnz) - np.repeat(pod.indptr[:-1], dulj)
        idx = np.zeros((len(rb), L), dtype=np.int64)
        w = np.zeros((len(rb), L), dtype=np.float32)
        idx[red_nnz, poz] = pod.indices
        w[red_nnz, poz] = pod.data
        maska = np.zeros((len(rb), L), dtype=np.float32)
        maska[red_nnz, poz] = 1
        idx, w, maska = (torch.as_tensor(a, device=UREDJAJ) for a in (idx, w, maska))
        Yp = Y[idx] * maska[..., None]                                   # (b, L, d)
        c = alfa * w                                                     # (b, L)
        A = A0 + Yp.transpose(1, 2) @ (c[..., None] * Yp)                # (b, d, d)
        rhs = ((1 + c)[..., None] * Yp).sum(1)                           # (b, d)
        Lc = torch.linalg.cholesky(A)
        X[torch.as_tensor(rb, device=UREDJAJ)] = torch.cholesky_solve(rhs[..., None], Lc)[..., 0]
    return X


class ImplicitniALS(Kolaborativni):
    ime = "implicitni ALS"
    prostor = {"d": _izbor(32, 64, 128, 256), "alfa": _log(1, 100), "lam": _log(1e-3, 10), "h": H}
    ITERACIJE = 15

    def _uci(self, X):
        g = torch.Generator(device="cpu").manual_seed(0)
        d = self.hp["d"]
        Y = (torch.randn((X.shape[1], d), generator=g) * 0.01).to(UREDJAJ)
        Xt = sp.csr_matrix(X.T)
        for _ in range(self.ITERACIJE):
            U = _als_strana(X, Y, self.hp["alfa"], self.hp["lam"])
            Y = _als_strana(Xt, U, self.hp["alfa"], self.hp["lam"])
        self.Y = Y

    def _ocjene_J(self, X, kupci):
        U = _als_strana(X, self.Y, self.hp["alfa"], self.hp["lam"])
        return U @ self.Y.T


class LightGCN(Kolaborativni):
    """LightGCN (He i sur., 2020) s gubitkom BPR. Pozitivni parovi uzorkuju se razmjerno
    tezini w_ui, negativni jednoliko. Kupci izvan filtriranog grafa predstavljaju se
    tezinskim zbrojem konacnih embeddinga proizvoda iz svoje povijesti."""
    ime = "LightGCN"
    prostor = {"d": _izbor(64, 128, 256), "slojevi": _izbor(0, 1, 2, 3, 4),
               "lr": _log(1e-4, 1e-2), "lam": _log(1e-6, 1e-3), "h": H}
    EPOHE = 40
    GRUPA = 8192
    KORAKA = 100

    def _uci(self, X):
        torch.manual_seed(0)
        X = X.tocoo()
        n_u, n_i = X.shape
        u = torch.as_tensor(X.row, dtype=torch.long, device=UREDJAJ)
        i = torch.as_tensor(X.col, dtype=torch.long, device=UREDJAJ)
        du = torch.bincount(u, minlength=n_u).float()
        di = torch.bincount(i, minlength=n_i).float()
        v = 1 / torch.sqrt(du[u] * di[i])
        A = torch.sparse_coo_tensor(torch.stack([torch.cat([u, n_u + i]), torch.cat([n_u + i, u])]),
                                    torch.cat([v, v]), (n_u + n_i, n_u + n_i)).coalesce().to_sparse_csr()
        E0 = torch.nn.Parameter(torch.randn((n_u + n_i, self.hp["d"]), device=UREDJAJ) * 0.1)
        opt = torch.optim.Adam([E0], lr=self.hp["lr"])
        kum = torch.cumsum(torch.as_tensor(X.data, dtype=torch.float64, device=UREDJAJ), 0)

        def sirenje(E):
            slojevi, Ek = [E], E
            for _ in range(self.hp["slojevi"]):
                Ek = A @ Ek
                slojevi.append(Ek)
            return torch.stack(slojevi).mean(0)

        # svaki korak siri cijeli graf, pa se broj koraka po epohi ogranicava na KORAKA,
        # a grupa povecava tako da epoha i dalje obuhvati ~nnz parova (mijenja samo H&M)
        koraka = max(1, min(X.nnz // self.GRUPA, self.KORAKA))
        grupa = max(self.GRUPA, -(-X.nnz // koraka)) if koraka == self.KORAKA else self.GRUPA
        for _ in range(self.EPOHE):
            for _ in range(koraka):
                idx = torch.searchsorted(kum, torch.rand(grupa, device=UREDJAJ, dtype=torch.float64) * kum[-1])
                idx = idx.clamp_max(len(kum) - 1)
                uu, ii = u[idx], n_u + i[idx]
                jj = n_u + torch.randint(0, n_i, (grupa,), device=UREDJAJ)
                E = sirenje(E0)
                razlika = (E[uu] * (E[ii] - E[jj])).sum(1)
                reg = (E0[uu] ** 2 + E0[ii] ** 2 + E0[jj] ** 2).sum() / (2 * grupa)
                gubitak = -torch.nn.functional.logsigmoid(razlika).mean() + self.hp["lam"] * reg
                opt.zero_grad()
                gubitak.backward()
                opt.step()
        with torch.no_grad():
            E = sirenje(E0)
        self.Eu, self.Ei = E[:n_u].detach(), E[n_u:].detach()

    def _ocjene_J(self, X, kupci):
        red = self.red_kupca[kupci]
        U = _gusto(X) @ self.Ei
        poznat = red >= 0
        if poznat.any():
            U[torch.as_tensor(np.flatnonzero(poznat), device=UREDJAJ)] = self.Eu[torch.as_tensor(red[poznat], device=UREDJAJ)]
        return U @ self.Ei.T


def _nadopuni(M, prazno):
    """csr -> (n, najvise) matrica indeksa stupaca, nadopunjena vrijednoscu `prazno`."""
    M = sp.csr_matrix(M)
    dulj = np.diff(M.indptr)
    L = max(1, int(dulj.max()) if len(dulj) else 1)
    out = np.full((M.shape[0], L), prazno, dtype=np.int64)
    red = np.repeat(np.arange(M.shape[0]), dulj)
    poz = np.arange(M.nnz) - np.repeat(M.indptr[:-1], dulj)
    out[red, poz] = M.indices
    return out


class LightFM(Model):
    """LightFM (Kula, 2015), reimplementiran u PyTorchu: kupac i proizvod su zbroj embeddinga
    svojih znacajki (identifikator + metapodaci), ocjena je u.v + b_i. Gubitak BPR ili WARP;
    WARP se aproksimira uzorkovanjem NEG negativa: tezina log(1 + procijenjeni rang), a rang se
    procjenjuje iz udjela negativa koji krse marginu. Identifikatore imaju samo kupci i proizvodi
    nakon filtra; ostali proizvodi imaju samo metapodatke, a kupci izvan filtra predstavljaju se
    tezinskim prosjekom vektora proizvoda iz povijesti (kao kod LightGCN-a)."""
    ime = "LightFM"
    prostor = {"d": _izbor(32, 64, 128, 256), "gubitak": _izbor("bpr", "warp"),
               "reg": _log(1e-6, 1e-3), "lr": _log(5e-3, 1e-1), "h": H}
    EPOHE = 20
    GRUPA = 8192
    NEG = 32

    def _fit(self, faza):
        from .podaci import znacajke_kupaca, znacajke_proizvoda
        torch.manual_seed(0)
        kupci, proizvodi = faza.filtar()
        n_p = faza.n_proizvoda
        J = np.flatnonzero(proizvodi)
        self.red_kupca = np.full(faza.n_kupaca, -1, dtype=np.int64)
        self.red_kupca[kupci] = np.arange(kupci.sum())
        # znacajke proizvoda: [identifikator za J | metapodaci]
        Pm = znacajke_proizvoda(faza.skup)
        ident = sp.csr_matrix((np.ones(len(J), dtype=np.float32), (J, np.arange(len(J)))), shape=(n_p, len(J)))
        FP = sp.hstack([ident, Pm]).tocsr()
        self.n_fp = FP.shape[1]
        self.idx_p = torch.as_tensor(_nadopuni(FP, self.n_fp), device=UREDJAJ)
        self.ima_p = torch.as_tensor(FP.getnnz(axis=1) > 0, device=UREDJAJ)
        # znacajke kupaca: [identifikator za kupce nakon filtra | metapodaci]
        Km = znacajke_kupaca(faza.skup)
        kf = np.flatnonzero(kupci)
        FK = sp.hstack([sp.identity(len(kf), dtype=np.float32, format="csr"), Km[kf]]).tocsr()
        self.n_fk, self.n_kf = FK.shape[1], len(kf)
        self.Km = Km.tocsr()
        idx_k = torch.as_tensor(_nadopuni(FK, self.n_fk), device=UREDJAJ)

        d = self.hp["d"]
        self.EP = torch.nn.Embedding(self.n_fp + 1, d, padding_idx=self.n_fp).to(UREDJAJ)
        self.BP = torch.nn.Embedding(self.n_fp + 1, 1, padding_idx=self.n_fp).to(UREDJAJ)
        self.EK = torch.nn.Embedding(self.n_fk + 1, d, padding_idx=self.n_fk).to(UREDJAJ)
        for e in (self.EP, self.EK):
            torch.nn.init.normal_(e.weight, std=1 / d)
            e.weight.data[-1] = 0
        torch.nn.init.zeros_(self.BP.weight)
        params = list(self.EP.parameters()) + list(self.BP.parameters()) + list(self.EK.parameters())
        opt = torch.optim.Adagrad(params, lr=self.hp["lr"])

        X = faza.matrica(self.hp["h"])[kf][:, J].tocoo()
        u = torch.as_tensor(X.row, dtype=torch.long, device=UREDJAJ)
        i = torch.as_tensor(X.col, dtype=torch.long, device=UREDJAJ)          # polozaj u J
        kum = torch.cumsum(torch.as_tensor(X.data, dtype=torch.float64, device=UREDJAJ), 0)
        idx_J = self.idx_p[torch.as_tensor(J, device=UREDJAJ)]
        reg, warp = self.hp["reg"], self.hp["gubitak"] == "warp"
        koraka = max(1, X.nnz // self.GRUPA)
        for _ in range(self.EPOHE):
            for _ in range(koraka):
                idx = torch.searchsorted(kum, torch.rand(self.GRUPA, device=UREDJAJ, dtype=torch.float64) * kum[-1])
                idx = idx.clamp_max(len(kum) - 1)
                VJ = self.EP(idx_J).sum(1)                                           # (|J|, d)
                bJ = self.BP(idx_J).sum((1, 2))
                U = self.EK(idx_k[u[idx]]).sum(1)                                   # (B, d)
                pi = i[idx]
                Vp = VJ[pi]
                sp_ = (U * Vp).sum(1) + bJ[pi]
                if warp:
                    ni = torch.randint(0, len(J), (self.GRUPA, self.NEG), device=UREDJAJ)
                    Vn = VJ[ni]                                                      # (B, NEG, d)
                    sn = (U[:, None] * Vn).sum(2) + bJ[ni]
                    krse = sn > sp_[:, None] - 1
                    rang = krse.sum(1).float() * (len(J) - 1) / self.NEG
                    tezina = torch.log1p(rang)
                    najgori = torch.where(krse, sn, torch.full_like(sn, -1e9)).max(1).values
                    gub = (tezina * torch.relu(1 - sp_ + najgori)).mean()
                    reg_v = (Vn ** 2).sum((1, 2)) / self.NEG
                else:
                    ni = torch.randint(0, len(J), (self.GRUPA,), device=UREDJAJ)
                    Vn = VJ[ni]
                    sn = (U * Vn).sum(1) + bJ[ni]
                    gub = -torch.nn.functional.logsigmoid(sp_ - sn).mean()
                    reg_v = (Vn ** 2).sum(1)
                gub = gub + reg * ((U ** 2).sum(1) + (Vp ** 2).sum(1) + reg_v).mean()
                opt.zero_grad()
                gub.backward()
                opt.step()
        with torch.no_grad():
            self.V = torch.cat([self.EP(self.idx_p[s:s + 16384]).sum(1) for s in range(0, n_p, 16384)])
            self.b = torch.cat([self.BP(self.idx_p[s:s + 16384]).sum((1, 2)) for s in range(0, n_p, 16384)])
            self.Uf = self.EK(idx_k).sum(1)
        self.W = faza.matrica(self.hp["h"])
        self.osnova = self.rezerva / (self.rezerva.max() + 1) + NEPOZNATI

    def ocjene(self, kupci):
        kupci = np.asarray(kupci)
        red = self.red_kupca[kupci]
        X = self.W[kupci]
        povijest = X.getnnz(axis=1) > 0
        meta = self.Km[kupci].getnnz(axis=1) > 0 if self.Km.shape[1] else np.zeros(len(kupci), bool)
        oc = self.rezerva.expand(len(kupci), -1).clone()
        with torch.no_grad():
            U = torch.zeros((len(kupci), self.V.shape[1]), device=UREDJAJ)
            # kupci izvan filtra: prosjek vektora proizvoda iz povijesti (+ metapodaci ako postoje)
            p = np.flatnonzero(povijest & (red < 0))
            if len(p):
                xs = X[p]
                zbroj = torch.as_tensor(np.asarray(xs.sum(axis=1), dtype=np.float32), device=UREDJAJ)
                U[torch.as_tensor(p, device=UREDJAJ)] = (_rijetko(xs) @ self.V) / zbroj
            m = np.flatnonzero(meta & (red < 0))
            if len(m):
                idx = _nadopuni(self.Km[kupci[m]], -1)
                idx = np.where(idx >= 0, idx + self.n_kf, self.n_fk)    # metapodaci su iza identifikatora
                U[torch.as_tensor(m, device=UREDJAJ)] += self.EK(torch.as_tensor(idx, device=UREDJAJ)).sum(1)
            z = np.flatnonzero(red >= 0)
            if len(z):
                U[torch.as_tensor(z, device=UREDJAJ)] = self.Uf[torch.as_tensor(red[z], device=UREDJAJ)]
            imaju = np.flatnonzero(povijest | meta | (red >= 0))
            if len(imaju):
                it = torch.as_tensor(imaju, device=UREDJAJ)
                s = U[it] @ self.V.T + self.b
                oc[it] = torch.where(self.ima_p, s, self.osnova)
        return oc


def _rijetko(x):
    """scipy csr -> rijetki torch CSR tenzor na UREDJAJ (za mnozenje s gustom matricom)."""
    x = sp.csr_matrix(x, dtype=np.float32)
    return torch.sparse_csr_tensor(torch.as_tensor(x.indptr, dtype=torch.int64), torch.as_tensor(x.indices, dtype=torch.int64),
                                   torch.as_tensor(x.data), size=x.shape).to(UREDJAJ)


class Sadrzajni(Model):
    """Samostalni sadrzajni model: z_u je prosjek sadrzajnih vektora proizvoda iz povijesti
    kupca (tezine w_ui), ocjena je z_u . c_i. Koriste se svi dostupni vektori skupa
    (podaci/obradjeno/<skup>_tekst.npy, _slika.npy), svaki normiran, spojeni u jedan vektor.
    Proizvodi bez vektora dolaze iza ostalih, poredani po popularnosti."""
    ime = "Sadržajni model"
    prostor = {"h": H}

    def _fit(self, faza):
        from .podaci import PREDMEMORIJA
        dijelovi = [np.load(p).astype(np.float32) for v in ("tekst", "slika")
                    if (p := PREDMEMORIJA / f"{faza.skup}_{v}.npy").exists()]
        if not dijelovi:
            raise FileNotFoundError("nema sadrzajnih vektora: pokrenuti skripte/embeddinzi.py")
        C = np.hstack(dijelovi) / np.sqrt(len(dijelovi))
        self.C = C
        self.Ct = torch.tensor(C, device=UREDJAJ)
        self.ima = torch.tensor(np.abs(C).sum(1) > 0, device=UREDJAJ)
        self.W = faza.matrica(self.hp["h"])
        self.osnova = self.rezerva / (self.rezerva.max() + 1) + NEPOZNATI

    def ocjene(self, kupci):
        X = self.W[kupci]
        z = np.asarray(X @ self.C)                       # (b, d), zbroj s tezinama
        poznati = np.flatnonzero(np.abs(z).sum(1) > 0)
        oc = self.rezerva.expand(len(kupci), -1).clone()
        if len(poznati):
            zt = torch.tensor(z[poznati], device=UREDJAJ)
            s = zt @ self.Ct.T
            s = torch.where(self.ima, s, self.osnova)
            oc[torch.as_tensor(poznati, device=UREDJAJ)] = s
        return oc


def _sadrzajni_vektori(skup, vrsta):
    from .podaci import PREDMEMORIJA
    p = PREDMEMORIJA / f"{skup}_{vrsta}.npy"
    return np.load(p).astype(np.float32) if p.exists() else None


def _povijest(W, L):
    """Za svaki redak csr matrice W do L stupaca s najvecom tezinom: (indeksi, tezine), nadopunjeno s -1 / 0."""
    W = sp.csr_matrix(W)
    dulj = np.diff(W.indptr)
    red = np.repeat(np.arange(W.shape[0]), dulj)
    red_sort = np.lexsort((-W.data, red))                     # unutar retka po padajucoj tezini
    poz = np.arange(W.nnz) - np.repeat(W.indptr[:-1], dulj)
    zadrzi = poz < L
    idx = np.full((W.shape[0], L), -1, dtype=np.int32)
    tez = np.zeros((W.shape[0], L), dtype=np.float32)
    idx[red[zadrzi], poz[zadrzi]] = W.indices[red_sort][zadrzi]
    tez[red[zadrzi], poz[zadrzi]] = W.data[red_sort][zadrzi]
    return idx, tez


class _Toranj(torch.nn.Module):
    def __init__(self, d, slojevi):
        super().__init__()
        s = []
        for k in range(slojevi):
            s.append(torch.nn.Linear(d, d))
            if k < slojevi - 1:
                s.append(torch.nn.ReLU())
        self.mlp = torch.nn.Sequential(*s)

    def forward(self, x):
        return torch.nn.functional.normalize(self.mlp(x), dim=-1)


class TwoTower(Model):
    """Two-tower model (Covington i sur., 2016; Yi i sur., 2019) s in-batch softmaxom i logQ korekcijom.

    Ulaz tornja proizvoda je zbroj sastavnica: identifikator (A0; samo proizvodi nakon filtra),
    metapodaci (A1), tekstualni vektor (A2), slikovni vektor (A3) i vremenske znacajke (A4:
    popularnost u zadnjih 7 i 30 dana, starost proizvoda). Ulaz tornja kupca je identifikator
    (samo kupci nakon filtra), tezinski prosjek ulaza proizvoda iz povijesti (do POVIJEST
    proizvoda s najvecom tezinom), metapodaci kupca (A1) i vremenske znacajke (A4: dani od
    zadnjeg dogadaja, broj dogadaja ukupno i u zadnjih 30 dana). Uci se na svim parovima iz
    ucenja (bez filtra); ciljni proizvod se izostavlja iz povijesti primjera. Vremenske
    znacajke racunaju se u trenutku T kraja ucenja, sto je pojednostavljenje."""
    ime = "Two-tower"
    ZNACAJKE = frozenset({"meta", "tekst", "slika", "vrijeme"})
    prostor = {"d": _izbor(64, 128, 256), "tau": _log(0.05, 1.0), "grupa": _izbor(512, 1024, 2048, 4096),
               "slojevi": _izbor(1, 2, 3), "h": H}
    EPOHE = 2       # zbog trajanja (H&M: ~2 min po epohi); jednako za sve razine ablacije
    POVIJEST = 50
    LR = 1e-3
    ISPUST_ID = 0.1     # vjerojatnost izostavljanja identifikatora u ucenju (pomaze novim entitetima)

    # --- ulazi tornja proizvoda ---
    def _ulaz_proizvoda(self, p, ucenje=False):
        """p: tenzor indeksa proizvoda (bilo kojeg oblika) -> (..., d)."""
        idx = self.id_p[p]
        if ucenje and self.ISPUST_ID:
            idx = torch.where(torch.rand(idx.shape, device=UREDJAJ) < self.ISPUST_ID, self.n_jp, idx)
        x = self.E_idp(idx)
        if self.meta_p is not None:
            x = x + self.E_metap(self.meta_p[p]).sum(-2)
        if self.tekst is not None:
            x = x + self.L_tekst(self.tekst[p].float())
        if self.slika is not None:
            x = x + self.L_slika(self.slika[p].float())
        if self.vrijeme_p is not None:
            x = x + self.L_vrp(self.vrijeme_p[p])
        return x

    def _ulaz_kupca(self, k, povijest, tez, cilj=None, ucenje=False):
        """k: indeksi kupaca (B,), povijest/tez: (B, L) na UREDJAJ; cilj: (B,) proizvod koji se izostavlja."""
        idx = self.id_k[k]
        if ucenje and self.ISPUST_ID:
            idx = torch.where(torch.rand(idx.shape, device=UREDJAJ) < self.ISPUST_ID, self.n_jk, idx)
        x = self.E_idk(idx)
        maska = (povijest >= 0).float() * tez
        if cilj is not None:
            maska = maska * (povijest != cilj[:, None]).float()
        h = self._ulaz_proizvoda(povijest.clamp_min(0))
        x = x + (h * maska[..., None]).sum(1) / maska.sum(1, keepdim=True).clamp_min(1e-6)
        if self.meta_k is not None:
            x = x + self.E_metak(self.meta_k[k]).sum(-2)
        if self.vrijeme_k is not None:
            x = x + self.L_vrk(self.vrijeme_k[k])
        return x

    def _fit(self, faza):
        from .podaci import DAN, znacajke_kupaca, znacajke_proizvoda
        torch.manual_seed(0)
        np.random.seed(0)
        Z = self.ZNACAJKE
        d = self.hp["d"]
        n_k, n_p = faza.n_kupaca, faza.n_proizvoda
        kupci, proizvodi = faza.filtar()
        T = lambda a: torch.as_tensor(a, device=UREDJAJ)  # noqa: E731

        # identifikatori (zadnji redak je "nepoznat")
        id_p = np.full(n_p, proizvodi.sum(), dtype=np.int64)
        id_p[proizvodi] = np.arange(proizvodi.sum())
        id_k = np.full(n_k, kupci.sum(), dtype=np.int64)
        id_k[kupci] = np.arange(kupci.sum())
        self.n_jp, self.n_jk = int(proizvodi.sum()), int(kupci.sum())
        self.id_p, self.id_k = T(id_p), T(id_k)
        self.E_idp = torch.nn.Embedding(self.n_jp + 1, d, padding_idx=self.n_jp)
        self.E_idk = torch.nn.Embedding(self.n_jk + 1, d, padding_idx=self.n_jk)
        moduli = [self.E_idp, self.E_idk]
        ima_p = proizvodi.copy()

        self.meta_p = self.meta_k = self.tekst = self.slika = self.vrijeme_p = self.vrijeme_k = None
        if "meta" in Z:
            Pm = znacajke_proizvoda(faza.skup)
            if Pm.shape[1]:
                self.meta_p = T(_nadopuni(Pm, Pm.shape[1]))
                self.E_metap = torch.nn.Embedding(Pm.shape[1] + 1, d, padding_idx=Pm.shape[1])
                moduli.append(self.E_metap)
                ima_p |= Pm.getnnz(axis=1) > 0
            Km = znacajke_kupaca(faza.skup)
            if Km.shape[1]:
                self.meta_k = T(_nadopuni(Km, Km.shape[1]))
                self.E_metak = torch.nn.Embedding(Km.shape[1] + 1, d, padding_idx=Km.shape[1])
                moduli.append(self.E_metak)
        for vrsta in ("tekst", "slika"):
            C = _sadrzajni_vektori(faza.skup, vrsta) if vrsta in Z else None
            if C is not None:
                setattr(self, vrsta, T(C).half())
                lin = torch.nn.Linear(C.shape[1], d)
                setattr(self, "L_" + vrsta, lin)
                moduli.append(lin)
                ima_p |= np.abs(C).sum(1) > 0
        if "vrijeme" in Z:
            uc = faza.ucenje
            prvi = np.full(n_p, faza.T, dtype=np.float64)
            np.minimum.at(prvi, uc["i"].values, uc["t"].values)
            vp = np.stack([np.log1p(faza.popularnost(7)), np.log1p(faza.popularnost(30)),
                           np.log1p((faza.T - prvi) / DAN)], 1)
            zadnji = np.full(n_k, faza.T - 3650 * DAN, dtype=np.float64)
            np.maximum.at(zadnji, uc["u"].values, uc["t"].values)
            nedavno = uc["t"].values > faza.T - 30 * DAN
            vk = np.stack([np.log1p((faza.T - zadnji) / DAN), np.log1p(faza.broj_kupca()),
                           np.log1p(np.bincount(uc["u"].values[nedavno], minlength=n_k))], 1)
            # skaliranje na [0, 1]; standardizacija je davala vrlo velike vrijednosti jer je
            # popularnost u zadnjih 7 dana za vecinu proizvoda nula, pa su te znacajke nadjacavale ostale
            vp = vp / (vp.max(0) + 1e-6)
            vk = vk / (vk.max(0) + 1e-6)
            self.vrijeme_p, self.vrijeme_k = T(vp.astype(np.float32)), T(vk.astype(np.float32))
            self.L_vrp, self.L_vrk = torch.nn.Linear(3, d), torch.nn.Linear(3, d)
            moduli += [self.L_vrp, self.L_vrk]
        self.T_p, self.T_k = _Toranj(d, self.hp["slojevi"]), _Toranj(d, self.hp["slojevi"])
        moduli += [self.T_p, self.T_k]
        self.moduli = torch.nn.ModuleList(moduli).to(UREDJAJ)
        self.ima_p = T(ima_p)

        # povijest svih kupaca (na CPU-u; po grupi se prenosi na karticu)
        self.W = faza.matrica(self.hp["h"])
        self.pov, self.pov_tez = _povijest(self.W, self.POVIJEST)

        X = self.W.tocoo()
        u, i = X.row.astype(np.int64), X.col.astype(np.int64)
        tez = X.data.astype(np.float64)
        kum = T(np.cumsum(tez))
        q = np.bincount(i, weights=tez, minlength=n_p)
        logq = T(np.log(np.maximum(q, 1e-12) / tez.sum()).astype(np.float32))
        u_t, i_t = T(u), T(i)
        opt = torch.optim.Adam(self.moduli.parameters(), lr=self.LR)
        B, tau = self.hp["grupa"], self.hp["tau"]
        koraka = max(1, len(u) // B)
        self.moduli.train()
        for _ in range(self.EPOHE):
            for _ in range(koraka):
                idx = torch.searchsorted(kum, torch.rand(B, device=UREDJAJ, dtype=torch.float64) * kum[-1])
                idx = idx.clamp_max(len(u) - 1)
                kb, pb = u_t[idx], i_t[idx]
                kb_np = kb.cpu().numpy()
                pov, ptez = T(self.pov[kb_np]).long(), T(self.pov_tez[kb_np])
                U = self.T_k(self._ulaz_kupca(kb, pov, ptez, cilj=pb, ucenje=True))
                V = self.T_p(self._ulaz_proizvoda(pb, ucenje=True))
                logit = U @ V.T / tau - logq[pb][None, :]
                isti = (pb[:, None] == pb[None, :]) & ~torch.eye(B, dtype=torch.bool, device=UREDJAJ)
                logit = logit.masked_fill(isti, -1e9)
                gub = torch.nn.functional.cross_entropy(logit, torch.arange(B, device=UREDJAJ))
                opt.zero_grad()
                gub.backward()
                opt.step()
        self.moduli.eval()
        with torch.no_grad():
            self.V = torch.cat([self.T_p(self._ulaz_proizvoda(T(np.arange(s, min(s + 16384, n_p)))))
                                for s in range(0, n_p, 16384)])
        self.osnova = self.rezerva / (self.rezerva.max() + 1) + NEPOZNATI
        # kupac ima predstavljanje ako ima identifikator, povijest ili metapodatke; vremenske znacajke
        # same nisu dovoljne, pa takvi kupci dobivaju popularnost kao i u ostalim modelima
        self.ima_k = (id_k < self.n_jk) | (self.pov[:, 0] >= 0)
        if self.meta_k is not None:
            self.ima_k |= znacajke_kupaca(faza.skup).getnnz(axis=1) > 0

    def ocjene(self, kupci):
        kupci = np.asarray(kupci)
        oc = self.rezerva.expand(len(kupci), -1).clone()
        imaju = np.flatnonzero(self.ima_k[kupci])
        if len(imaju):
            with torch.no_grad():
                k = kupci[imaju]
                kt = torch.as_tensor(k, device=UREDJAJ)
                U = self.T_k(self._ulaz_kupca(kt, torch.as_tensor(self.pov[k], device=UREDJAJ).long(),
                                              torch.as_tensor(self.pov_tez[k], device=UREDJAJ)))
                s = U @ self.V.T
                oc[torch.as_tensor(imaju, device=UREDJAJ)] = torch.where(self.ima_p, s, self.osnova)
        return oc


def _twotower(oznaka, znacajke):
    return type(f"TwoTower_{oznaka}", (TwoTower,), {"ime": f"Two-tower {oznaka}", "ZNACAJKE": frozenset(znacajke)})


_SVE = {"meta", "tekst", "slika", "vrijeme"}
ABLACIJA = {
    "twotower_A0": _twotower("A0", set()),
    "twotower_A1": _twotower("A1", {"meta"}),
    "twotower_A2": _twotower("A2", {"meta", "tekst"}),
    "twotower_A3": _twotower("A3", {"meta", "tekst", "slika"}),
    "twotower_A4": _twotower("A4", _SVE),
    **{f"twotower_bez_{z}": _twotower(f"A4 bez: {z}", _SVE - {z}) for z in sorted(_SVE)},
}

MODELI = {
    "popularnost": Popularnost,
    "ponovljene": PonovljeneKupnje,
    "puresvd": PureSVD,
    "als": ImplicitniALS,
    "ease": EASE,
    "lightgcn": LightGCN,
    "sadrzajni": Sadrzajni,
    "lightfm": LightFM,
    "twotower": TwoTower,
    **ABLACIJA,
}
