# Okruženje za eksperimente

Na ovom računalu Windows (Application Control) blokira dio binarnih datoteka iz conda-forge paketa.
Zato se okruženje radi s condom, a pakete s blokiranim DLL-ovima zamjenjuju PyPI izdanja.

```powershell
conda create -y -n diplomski -c conda-forge python=3.11 numpy scipy pandas pyarrow scikit-learn matplotlib implicit lightfm faiss-cpu hnswlib tqdm
$py = "$env:USERPROFILE\miniconda3\envs\diplomski\python.exe"
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install sentence-transformers pillow pytz
# zamjena blokiranih conda-forge paketa PyPI izdanjima
& $py -m pip install --force-reinstall --no-deps numpy==1.26.4 scipy==1.17.1 "pandas<3" "pyarrow<19" scikit-learn faiss-cpu matplotlib kiwisolver contourpy pillow
& $py -m pip uninstall -y kernels   # neobavezna ovisnost transformers; njezin _rust.pyd je blokiran
```

Provjera: `& $py -c "import numpy as np; np.linalg.inv(np.eye(500)+1); import torch; print(torch.cuda.is_available())"`

Pokretanje (iz korijena projekta):

```powershell
& $py skripte/eksperiment.py --skup amazon --pokusaji 20     # pretraga + test, rezultati/amazon/
& $py skripte/tablice_rezultata.py --skup amazon            # generirano/rezultati_amazon.tex
```
