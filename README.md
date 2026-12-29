# Embedding pristupi personaliziranim preporukama proizvoda u maloprodaji

Diplomski rad, Fakultet informatike, Sveučilište Jurja Dobrile u Puli. Mentor: izv. prof. dr. sc. Nikola Tanković.

Rad uspoređuje pristupe preporučivanju koji kupce i proizvode prikazuju vektorima u zajedničkom prostoru: matričnu faktorizaciju (PureSVD, implicitni ALS), linearni model EASE, grafovski LightGCN, sadržajni model (tekst i slike), LightFM i two-tower model, uz popularnost i ponovljene kupnje kao osnovne modele. Svi modeli imaju jednak proračun pretraživanja hiperparametara i vrednuju se na tri javna skupa podataka s kronološkom podjelom.

Gotov rad: [`main.pdf`](main.pdf).

## Glavni rezultati (NDCG@12 na testnom skupu)

| Skup | Najbolji | Drugi | Treći | Popularnost |
|---|---|---|---|---|
| H&M | implicitni ALS 0,0399 | LightGCN 0,0374 | ponovljene kupnje 0,0341 | 0,0140 |
| Amazon Video Games | two-tower 0,0189 | LightGCN 0,0179 | – | 0,0173 |
| RetailRocket | ponovljene kupnje 0,0575 | LightFM 0,0509 | LightGCN 0,0501 | 0,0113 |

- Nijedan model nije najbolji na svim skupovima; razlike najviše ovise o udjelu kupaca s poviješću.
- Ablacija two-tower modela pokazuje da poboljšanje donose ponajviše metapodaci, a ne arhitektura.
- Gotovo svi modeli daju preporuke za manje od 3 ms na grafičkoj kartici.

## Struktura

| Mapa / datoteka | Sadržaj |
|---|---|
| `main.tex`, `prva-i-druga-stranica/`, `sazetak.tex` | rad prema predlošku fakulteta |
| `1-uvod.tex` … `8-poglavlje.tex`, `X-zakljucak.tex`, `Y-dodatak.tex`, `Z-dodatak.tex`, `Z-pojmovnik.tex` | poglavlja i dodaci |
| `literatura.bib`, `hrunsrt.bst` | literatura i bibliografski stil (unsrt prilagođen hrvatskom) |
| `generirano/` | tablice i grafovi koje stvaraju skripte (ne uređivati ručno) |
| `skripte/preporuke/` | podjela podataka, metrike i modeli |
| `skripte/` | obrada skupova, eksperimenti, tablice, slike, učinkovitost, aplikacija |
| `rezultati/` | rezultati eksperimenata (JSON) i dnevnici |
| `aplikacija/` | interaktivna aplikacija (`index.html`, radi bez servera) |

## Pokretanje

Okruženje je opisano u [`skripte/OKRUZENJE.md`](skripte/OKRUZENJE.md) (Python 3.11, PyTorch s CUDA-om). Skupovi se preuzimaju u `podaci/` (vidi Dodatak A u radu): [H&M](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations), [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (Video Games) i [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset).

Iz korijena repozitorija:

```sh
python skripte/obrada_skupova.py                       # statistike skupova
python skripte/embeddinzi.py --skup hm --vrsta tekst    # i: amazon tekst, hm slika
python skripte/eksperiment.py --skup <skup> --pokusaji 20
python skripte/tablice_rezultata.py --skup <skup>
python skripte/tablica_hiperparametara.py              # odabrani hiperparametri
python skripte/analiza_povijesti.py --skup <skup>
python skripte/ucinkovitost.py --skup <skup>
python skripte/slike.py
python skripte/demo_podaci.py && python skripte/aplikacija.py
latexmk -pdf main.tex
```

`<skup>` je `hm`, `amazon` ili `retailrocket`. Za ablaciju: `eksperiment.py --skup hm --pokusaji 10 --modeli twotower_A0 twotower_A1 twotower_A2 twotower_A3 twotower_A4`.

## Aplikacija

`aplikacija/index.html` je namijenjena široj publici (obrana, nastava, predstavljanje) i otvara se izravno u pregledniku, bez servera.

**Priča.** Naslovni slajd i sedam koraka: problem, stvaran kupac, tri načina pogađanja, kako model uči sličnost, kako se mjeri uspjeh, nalazi i što dalje. Lista se gumbom „Dalje”, strelicama ili razmakom, a dijelovi pojedinog koraka otkrivaju se postupno, pa aplikacija služi i kao prezentacija (tipka P za veća slova).

| | |
|---|---|
| ![Kako se mjeri uspjeh: zadnji tjedan kupnji je skriven, a modeli pogađaju što će kupci kupiti](aplikacija/snimke/mjerenje.png) | ![Tri nalaza rada, svaki s jednom ključnom brojkom](aplikacija/snimke/nalazi.png) |
| *Mjerenje: šest mjeseci za učenje, zadnji tjedan skriven* | *Nalazi: jednostavno pobjeđuje složeno, presudno je poznavati kupca, novo je teško pogoditi* |

**Istraživanje.** Uz priču su dijelovi za samostalno istraživanje: demo u kojem se biraju proizvodi i odmah dobivaju preporuke, preporuke svih modela za stvarne testne kupce, karta proizvoda, rezultati na sva tri skupa i sve metrike iz rada.

| | |
|---|---|
| ![Rezultati: udio kupaca s barem jednim pogotkom za svaki model](aplikacija/snimke/rezultati.png) | ![Za stručnjake: NDCG@12, učinak povijesti kupca i Recall@12 po segmentima](aplikacija/snimke/strucnjaci.png) |
| *Rezultati za odabrani skup podataka* | *Za stručnjake: metrike i segmenti kupaca* |

Na snimkama su samo prikazi bez fotografija proizvoda.

Fotografije proizvoda H&M-a nisu u repozitoriju zbog uvjeta korištenja skupa; stvaraju ih `skripte/aplikacija.py` i `skripte/demo_podaci.py` iz preuzetih podataka. Slike Amazona učitavaju se s interneta.
