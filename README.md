# Diplomski rad: što još treba napraviti

Repozitorij je napravljen na predlošku Fakulteta informatike u Puli (*Thesis template for Faculty of Informatics in Pula*).

## Struktura projekta

| Mapa / datoteka | Sadržaj |
|---|---|
| `diplomski_prijedlog.pdf` | odobreni prijedlog |
| korijen | LaTeX izvor prema predlošku fakulteta: `main.tex`, `prva-i-druga-stranica/`, `sazetak.tex`, poglavlja `1-uvod.tex` … `8-poglavlje.tex`, `X-zakljucak.tex`, dodatak `Y-dodatak.tex`, `literatura.bib`, `hrunsrt.bst` i `main.pdf` |
| `generirano/` | tablica i grafovi koje stvara skripta (ne uređivati ručno) |
| `rad_prva_verzija/` | verzija prije pojednostavljivanja matematike |
| `skripte/obrada_skupova.py` | obrada skupova podataka |
| `skripte/preporuke/` | zajednički kod: podjela (`podaci.py`), metrike (`metrike.py`), modeli (`modeli.py`) |
| `skripte/eksperiment.py` | pretraga hiperparametara na validaciji i vrednovanje na testu |
| `skripte/tablice_rezultata.py` | tablice za poglavlje 8 u `generirano/` (točnost, najbolji model prema sljedećima, segmenti, ablacija) |
| `skripte/analiza_povijesti.py` | NDCG@12 po dostupnosti povijesti kupca i pokrivenost kataloga (`povijest_<skup>.tex`; ne treba grafičku karticu) |
| `skripte/OKRUZENJE.md` | instalacija okruženja `diplomski` (Python 3.11) |
| `rezultati/` | rezultati eksperimenata (JSON, preporuke, dnevnici) |
| `skripte/embeddinzi.py` | tekstualni i slikovni vektori proizvoda |
| `skripte/ucinkovitost.py` | latencija, veličina modela, HNSW |
| `skripte/aplikacija.py` | interaktivna aplikacija za obranu (`aplikacija/index.html`) |
| `skripte/demo_podaci.py` | podaci za interaktivni demo u aplikaciji (`aplikacija/demo.js`: 2 400 proizvoda H&M-a, vektori PureSVD-a i CLIP-a, karta proizvoda) |
| `podaci/` | preuzeti skupovi |

Prevođenje rada i obrada podataka:

```sh
python3 skripte/obrada_skupova.py        # iz korijena projekta
python skripte/eksperiment.py --skup amazon --pokusaji 20   # u okruženju diplomski
python skripte/tablice_rezultata.py --skup amazon
latexmk -pdf main.tex          # iz Git Basha (MiKTeX-ov latexmk treba Perl)
```

## Stanje i plan (26. 12. 2026., 13:30)

**26. 12. (20:00): prebačeno na predložak fakulteta.** Rad je u korijenu repozitorija `petarally/diplomski-recsys` prema predlošku (article, poglavlja kao `\section`, natbib; bibliografski stil ostaje `hrunsrt`, jer je `unsrtnat` engleski). Poglavlja su preimenovana prema predlošku (`01_uvod` → `1-uvod.tex`, … `09_zakljucak` → `X-zakljucak.tex`, `dodatak_a` → `Y-dodatak.tex`), a skripte pišu u `generirano/`. Prema predlošku su margine 1,25 in, jednostruki prored i popisi slika i tablica na kraju; rad ima 52 stranice. U `.gitignore` su podaci, `.npz` liste preporuka i fotografije H&M-a u aplikaciji (dok mentor ne potvrdi smiju li se objaviti). Na drugoj stranici treba upisati kolegij (sada „?”). Sigurnosna kopija stare mape `rad/`: `../backup_prije_predloska_2026-12-26.zip`.

**26. 12. (večer): svi eksperimenti gotovi.** LightGCN na H&M-u završio je u 16:05 (20 pokušaja ~5 h; odabran 1 sloj, d=256; test NDCG@12 0,0374, drugi iza ALS-a 0,0399, razlika 0,0025 [0,0019; 0,0031]). Regenerirane su tablice, `povijest_hm.tex`, slike i aplikacija; sve oznake za LightGCN u poglavljima 7–9 su popunjene, sažetak i Abstract dopunjeni rečenicom o LightGCN-u, tvrdnja o A3 na novim kupnjama potvrđena (A3 0,0292 > ALS 0,0278 > LightGCN 0,0190). Preostale oznake `\dopuniti`: sjeme (pogl. 7, po želji), izostavljanje po jedne skupine u ablaciji (pogl. 7: provesti ili izbaciti rečenicu), naslovnica i poveznica na repozitorij. Verzija za mentora je spremna.

**26. 12. (popodne): slike i aplikacija.** Nova skripta `skripte/slike.py` (bez torcha, ~2 min) crta 7 grafova u `generirano/slika_*.pdf` (pregled u `rezultati/slike_pregled/*.png`): točnost svih modela s intervalima, NDCG po dostupnosti povijesti, ablacija, toplinska karta segmenata, točnost prema memoriji i latenciji, osjetljivost na hiperparametre i primjer preporuka s fotografijama H&M-a. U poglavljima 3, 6 i 7 dodani su TikZ dijagrami (faktorizacija, HNSW, kronološka podjela). Makro `\slika{ime}{opis}` u `main.tex`. Rad ima 55 stranica. Aplikacija je preuređena u tri prikaza (Pregled, Preporuke kupcu s odabirom modela i „zanimljivim primjerima”, Svi rezultati), s načinom za prezentaciju (tipka P), prečacima 1/2/3, ←/→, R i adresama oblika `index.html#preporuke/hm/prez`. Amazonove slike učitavaju se s interneta. **Nakon LightGCN-a ponovno pokrenuti** `skripte/slike.py` i izgradnju aplikacije (`aplikacija_bez_torcha.py` iz scratchpada ili `aplikacija.py`, ~8 min). Fotografije H&M-a u radu: provjeriti s mentorom smiju li se prikazati (pravila natjecanja na Kaggleu).

**26. 12. (15:30): aplikacija v3** (za obranu, nastavu i predstavljanje investitorima). Šest prikaza: Početna (priča i glavni brojevi), Kako radi (karta 2 400 proizvoda koja se prebacuje između „ponašanja kupaca” i „izgleda”; klik na proizvod pokazuje susjede u oba prostora), Isprobaj sam (kupac bira proizvode ili brzi primjer i uživo dobiva preporuke popularnosti, PureSVD-a (kosinusna sličnost vektora proizvoda) i CLIP-a, uz „zbog ovoga”), Stvarni kupci, Rezultati (udio kupaca s barem jednim pogotkom) i Za stručnjake (sve metrike). Podatke za demo daje `skripte/demo_podaci.py` (~1 min, bez torcha; PureSVD s 128 dimenzija na H&M-u, zato nije isti model kao u radu). Ako se demo podaci ne mijenjaju, dovoljno je nakon LightGCN-a ponovno izgraditi aplikaciju; predložak je `skripte/aplikacija_predlozak.html`.


25. 12. u 21:50 pokrenut je `skripte\nastavi.ps1` (računanje za H&M, ~15 h). Etapa 2 je gotova (vidi „Etape rada").

**Važno:** od 21:51 do 21:55 Windows je blokirao učitavanje torcha (`WinError 4551 ... Application Control policy`, vjerojatno Smart App Control pri prvom učitavanju DLL-ova), pa je H&M LightGCN pao s izlaznim kodom 1. Ostali pali koraci bili su već gotovi. Kad se u `red_cekanja.txt` pojavi `red 4 gotov (nastavak)`, **istu naredbu treba pokrenuti još jednom**: preskočit će sve gotovo i izračunati samo H&M LightGCN (~3–5 h), tablice i njegovu učinkovitost (`nastavi.ps1` od 26. 12. mjeri samo modele koji nedostaju u `ucinkovitost.json`). Ne pokretati usporedno, jer dva posla na kartici prepune njezinu memoriju.

26. 12. u 06:21 prvi je prolaz gotov: H&M two-tower (test NDCG@12 0,0285), ablacija A0–A4 (0,0230 / 0,0320 / 0,0321 / 0,0325 / 0,0285) i učinkovitost za H&M bez LightGCN-a. **Sljedeće: ponovo pokrenuti `nastavi.ps1` za H&M LightGCN.** (`napredak.py` od 26. 12. „GREŠKA" prikazuje samo za nedovršene poslove i samo ako je greška novija od zadnjeg napretka; učinkovitost za RetailRocket broji 7 modela.)

Gotovo:
- Amazon i RetailRocket: svih 8 modela i učinkovitost. Amazon: two-tower je najbolji (NDCG@12 0,0189), značajno ispred LightGCN-a (0,0179) i popularnosti. RetailRocket: najbolje su ponovljene kupnje (0,0575), značajno ispred LightFM-a (0,0509) i LightGCN-a (0,0501); two-tower 0,0241.
- Kolaborativni modeli za 79 % testnih kupaca Amazona i 83 % RetailRocketa nemaju povijest u filtru, pa im preporučuju popularnost zadnjih 30 dana. Razlike među modelima nastaju samo na ostatku (tablice `povijest_<skup>.tex`).
- Tekstualni vektori za Amazon i H&M, slikovni vektori za H&M (CLIP, 104.106 slika).
- H&M: popularnost, ponovljene, PureSVD, ALS (test NDCG@12 0,0399), EASE i sadržajni model (0,0266).
- H&M LightFM: gotov 20. 12. u 23:58 (NDCG@12 0,0329).
- Generirane tablice uključene u poglavlje 8.

Što je pošlo krivo 20. 12.:
- Noću (0:20–9:25) su H&M EASE i CLIP istodobno radili na kartici, prepunili njezinu memoriju i radili desetke puta sporije. Izgubljeno je ~9 h.
- LightGCN na H&M-u (~6 mil. interakcija) širio je cijeli graf u svakom od 754 koraka po epohi. Najveća kombinacija trajala je 4,5 h po pokušaju, pa je zaustavljen nakon 3 pokušaja.
- Ispravak: najviše 100 koraka po epohi, s većom grupom (`LightGCN.KORAKA` u `modeli.py`). Amazon (85–92 koraka) i RetailRocket (45–47) se ne mijenjaju. Treba spomenuti u poglavlju 7, u odjeljku Provedba modela.

Noć 20.–21. 12.: gotovi su Amazon i RetailRocket (LightFM, two-tower, učinkovitost) te H&M LightFM. H&M two-tower nije pokrenut, jer ne bi sigurno završio do 05:00.

Preostaje računanje (~14–16 h ukupno, pokreće se jednom naredbom; vidi „Upute za nastavak"):

| # | Zadatak | Procjena |
|---|---|---|
| 1 | H&M: two-tower, 20 pokušaja | ~6 h |
| 2 | H&M: LightGCN, 20 pokušaja, ubrzan; zatim tablice | ~3–5 h |
| 3 | Ablacija A0–A4 na H&M, 10 pokušaja po razini | ~5 h |
| 4 | Učinkovitost za H&M (latencija s HNSW/FAISS, memorija, osvježavanje) | ~15 min |

## Upute za nastavak (nakon godišnjeg)

### Korak 1: računanje

Pokreće se navečer, jer traje ~15 h, ili kroz dvije večeri, jer se prekinuti posao nastavlja.

1. Otvori PowerShell u korijenu projekta:
   ```powershell
   cd C:\Users\HP\Downloads\diplomski\diplomski
   ```
2. Pokreni nastavak:
   ```powershell
   powershell -NoProfile -File skripte\nastavi.ps1
   ```
   - Skripta redom pokreće sve što nedostaje. Gotovi modeli i vektori se preskaču, a ponavlja se samo model koji je bio prekinut.
   - Dok radi, računalo ne ide u stanje mirovanja. Ekran se smije ugasiti, a prozor PowerShella mora ostati otvoren.
   - Ako računanje već radi, skripta odbija pokretanje.
3. Napredak (u drugom prozoru PowerShella, prekid s Ctrl+C):
   ```powershell
   cd C:\Users\HP\Downloads\diplomski\diplomski
   & "$env:USERPROFILE\miniconda3\envs\diplomski\python.exe" skripte\napredak.py --prati
   ```
4. Kraj: u `rezultati\red_cekanja.txt` piše `red 4 gotov (nastavak)`.
5. Prekid: zatvori prozor ili pritisni Ctrl+C. Kasnije opet pokreni istu naredbu iz točke 2.

### Korak 2: nova sesija s Claudeom

Može usporedno s računanjem, jer pisanje teksta ne treba grafičku karticu.

1. Otvori Claude Code u mapi projekta.
2. Napiši: **„Prouči readme.md i nastavi s etapom 2."**

Claude tada:
- provjerava rezultate i osvježava tablice;
- piše poglavlja 7 (napomena o LightGCN-u), 8 i 9 te sažetak i Abstract;
- gradi aplikaciju sa sva tri skupa.

Za to trebaju 2–3 etape po ~2 h (vidi „Etape rada").

### Korak 3: samo ti

- dogovor s mentorom (posebno 6 mjeseci H&M-a i jedno sjeme);
- naslovnica;
- poveznica na repozitorij u Dodatku A;
- provjera referenci: Claude ih je provjerio 26. 12. (ispravljen autor u Hou i sur. 2024, dodani zbornik i stranice za Kula 2015, ujednačeni nazivi zbornika i dodane stranice); stara verzija nije u projektu, nego u scratchpadu sesije. Preporuka: prije predaje usporediti barem par unosa s Google Scholarom i provjeriti traži li fakultet DOI ili datum pristupa za Kaggle skupove;
- pravila fakulteta o korištenju AI-ja;
- lektura.

## Etape rada (najviše ~2 h svaka)

Od nastavka računanje pokreće `skripte\nastavi.ps1` (vidi „Upute za nastavak"), pa sesija s Claudeom ne mora biti otvorena dok se računa.

| Etapa | Kada | Sadržaj | Uvjet |
|---|---|---|---|
| 1 ✓ | 19. 12. večer | Pokretanje redova čekanja | – |
| 2 ✓ | 25. 12. | Rezultati provjereni; nova tablica „najbolji prema sljedećima" i `analiza_povijesti.py`; napomena o ubrzanju LightGCN-a u poglavlju 7 (ostaje oznaka za izmjereno trajanje na H&M-u); u poglavlju 8 rasprava za Amazon i RetailRocket te usporedba skupova (bez H&M-a); aplikacija izgrađena sa sva tri skupa (H&M zasad bez two-towera i LightGCN-a) | – |
| 3 ✓ (osim LightGCN-a) | 26. 12. | Napisano: rasprava za H&M s tablicom povijesti (18 % kupaca bez povijesti; LightFM i two-tower njima računaju vektor iz metapodataka i lošiji su od popularnosti), dopuna usporedbe skupova, rasprava po segmentima, pojašnjenje u poglavlju 7 da se statistike odnose na cijeli H&M, a ne na 6 mjeseci. Izvorni plan: Dovršiti usporedbu s H&M-om (two-tower, LightGCN): `analiza_povijesti.py --skup hm`, rasprava za H&M i dopuna usporedbe skupova; trajanje pokušaja LightGCN-a na H&M-u u poglavlju 7 (iz dnevnika); rasprava po segmentima (hladni start, ponovljene i nove kupnje) | H&M two-tower i LightGCN gotovi |
| 4 ✓ (LightGCN na H&M-u upisan 26. 12. navečer) | 26. 12. | Pad na A4 dopunjen: nešto više od polovice dolazi od kupaca bez povijesti (0,0131 → 0,0006), jer im je broj dana od zadnjeg događaja 10 godina, izvan raspona iz učenja. Poglavlje 9 (odgovori na pitanja, dopunjena ograničenja), sažetak i Abstract s rezultatima napisani. Reference provjerene (vidi „Korak 3"). ~~Ablacija~~ (napisano 26. 12.: tablica ima i razliku prema prethodnoj razini; sve razine imaju iste hiperparametre jer pretraga koristi isto sjeme; A4 = osnovni two-tower; pad na A4 objašnjen time što se vremenske značajke računaju u trenutku T, a ne u trenutku događaja; u poglavlju 9 navesti kao ograničenje, uz slabu pretragu za two-tower) i ~~učinkovitost~~ (napisano 26. 12.; ispravljena tvrdnja da svi modeli vektor kupca računaju iz povijesti: LightFM i LightGCN kupcima iz filtra daju naučeni vektor; niže preklapanje HNSW-a na Amazonu i RetailRocketu (0,86–0,88) posljedica je mjerenja, jer ~12 % upita ima povijest samo izvan filtra; po želji ispraviti u `ucinkovitost.py` i ponovno izmjeriti, ~15 min po skupu) u poglavlju 8; odgovori na istraživačka pitanja u poglavlju 9; sažetak i Abstract; završna izgradnja aplikacije i readmea | `red 4 gotov (nastavak)` |
| 5 (po želji) | nakon 4 | Ablacija izostavljanjem po jedne skupine i više sjemena za neuronske modele (~10 h računanja preko noći), zatim dopuna teksta (~1 h) | odluka |

## 1. Podaci

- [x] Amazon Reviews 2023, kategorija Video Games: preuzet i obrađen
- [x] H&M: preuzeti `transactions_train.csv`, `articles.csv`, `customers.csv` i fotografije u `podaci/hm/`
- [x] RetailRocket: preuzeti `events.csv` (i svojstva proizvoda) u `podaci/retailrocket/`
- [x] Ponovno pokrenuti skriptu na sva tri skupa (statistike u `generirano/`)
- [x] U poglavlju 7 komentirati statistike za H&M i RetailRocket
- [x] Osigurati prostor za fotografije H&M: 105 100 fotografija (33 GB) na disku C:, slobodno još 63 GB

## 2. Dogovoriti s mentorom

Sve odluke u ovom odjeljku su provedene i opisane u radu; ostaje da ih mentor potvrdi (uz verziju rada). Dodatno pitati smiju li se u radu i aplikaciji prikazivati fotografije H&M-a (pravila natjecanja na Kaggleu).

- [ ] Kategorija Amazon skupa (trenutno Video Games)
- [ ] Amazon: testno i validacijsko razdoblje po 365 dana, jer u zadnjem tjednu ima samo 100 recenzija
- [ ] Amazon: nema ponovljenih kupnji, a gotovo 96 % kupaca ima manje od 5 recenzija
- [ ] Validacija na razdoblju prije testnog
- [ ] Metrike za K = 12 i 50; "malo interakcija" znači manje od 5
- [ ] Kandidati uključuju i proizvode koji se prvi put pojavljuju u testnom razdoblju
- [ ] Ablacija: kumulativno i izostavljanjem po jedne skupine značajki. Zbog trajanja je privremeno samo kumulativna, samo na H&M i s 10 pokušaja po razini; varijante s izostavljanjem su napisane (`twotower_bez_*`) i pokreću se ako bude vremena
- [ ] Rasponi hiperparametara (tablica u poglavlju 7)
- [ ] Manje matematike: dokazi su uklonjeni, a prijedlog najavljuje matematičke osnove
- [ ] RetailRocket: težine događaja β (privremeno view 1, addtocart 3, transaction 5) i što čini G_u (privremeno addtocart i transaction)
- [ ] Amazon: već recenzirani proizvodi izostavljaju se iz preporuka (pa su ponovljene kupnje = popularnost)
- [ ] Kupci bez povijesti nad filtriranim proizvodima dobivaju popularnost zadnjih 30 dana
- [x] H&M: podskup su zadnjih 6 mjeseci (odlučeno 19. 12. 2026.; cijeli skup ne stane u EASE)

## 3. Programski dio

- [x] Predobrada i kronološka podjela koje modeli mogu koristiti
- [x] Metrike (Recall, NDCG, MAP), segmenti i bootstrap intervali
- [x] Osnovni modeli: popularnost i ponovljene kupnje
- [x] PureSVD, implicitni ALS, EASE (pokrenuti na Amazonu, 20 pokušaja)
- [x] LightGCN (Amazon: 20 pokušaja, najbolji model, NDCG@12 0,0179 prema 0,0173 za popularnost)
- [x] Sadržajni model (tekstualni i slikovni embeddinzi): pokrenut na sva tri skupa (na RetailRocketu nema sadržaja proizvoda)
- [x] LightFM: vlastita implementacija u PyTorchu (instalirani `lightfm` se na Windowsu ruši); BPR i WARP (WARP aproksimiran uzorkovanjem 32 negativa); pokretanje u redu 3
- [x] Two-tower model i ablacija A0–A4: napisano i provjereno na Amazonu (2 epohe po pokušaju zbog trajanja); pokretanje u redu 3
- [x] BPR i DeepWalk/node2vec: nisu zasebno uključeni (BPR se koristi kao gubitak LightGCN-a i LightFM-a, a LightGCN s 0 slojeva je MF s BPR-om); opisani samo u teorijskom dijelu
- [x] Podešavanje hiperparametara: nasumična pretraga s 20 pokušaja za sve modele (ablacija 10 po razini); potvrditi s mentorom
- [x] Mjerenje latencije (uz HNSW/FAISS), memorije i vremena osvježavanja: `skripte/ucinkovitost.py` (pokretanje u redu 4)

## 4. Tekst rada

Mjesta koja nedostaju u PDF-u su označena crvenom oznakom `[DOPUNITI: ...]`.

- [ ] Naslovnica (predložak): upisan naslov; ostaje kolegij na drugoj stranici i potvrditi mjesec predaje (ožujak 2027.)
- [x] Poglavlje 7: broj pokušaja (20), hardver, verzije, 6 mjeseci H&M i opis provedbe modela upisani; ostaju dvije oznake: više sjemena i ablacija izostavljanjem (ako bude vremena)
- [x] Poglavlje 8: rasprava za sva tri skupa, segmenti, ablacija i učinkovitost (26. 12.)
- [x] Poglavlje 9: odgovori na istraživačka pitanja i ograničenja
- [x] Dodatak A: upute za reproduciranje i poveznica na repozitorij
- [x] Sažetak i Abstract usklađeni s provedenim i s rezultatima

## 5. Provjere prije predaje

- [x] Reference provjerene (26. 12.): autori, godine, stranice i nazivi zbornika prema DBLP-u i izdavačima; godina za RetailRocket nije potvrđena
- [ ] Ručno provjeriti tvrdnje koje se pripisuju izvorima (barem za ključne radove)
- [x] Brojke o skupovima iz prijedloga provjerene na sirovim podacima (26. 12.): H&M 31 788 324 transakcije, 1 371 980 kupaca, 105 542 artikla, rujan 2018. – rujan 2020.; RetailRocket 2 756 101 događaj (2 664 312 / 69 332 / 22 457), 1 407 580 posjetitelja, svibanj – rujan 2015.
- [ ] Proći formule i objašnjenja
- [x] Primijenjen predložak Fakulteta informatike u Puli (26. 12.)
- [ ] Provjeriti pravila fakulteta o korištenju AI alata
- [ ] Lektura
- [ ] U PDF-u ne smije ostati nijedna oznaka `DOPUNITI`

## 6. Prezentacija i obrana

- [x] Interaktivna aplikacija (`skripte/aplikacija.py` gradi `aplikacija/index.html`, radi bez servera; slike Amazona učitavaju se s interneta, H&M lokalno). Nakon svih eksperimenata ponovno pokrenuti skriptu. Opis: za odabranog kupca usporedno prikazati preporuke različitih modela (s fotografijama i opisima proizvoda), stvarne kupnje iz testnog razdoblja te metrike i segmente (npr. kupac s malo interakcija, novi proizvodi)
