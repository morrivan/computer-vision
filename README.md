# Computer Vision

Assignment del corso di **Visione Artificiale** (A.A. 2025/26), Università degli Studi di Palermo.

## Contenuto

| Cartella | Argomento | Tecniche principali |
|---|---|---|
| [`01-image-registration`](01-image-registration) | Registrazione di immagini intensity-based | Mutual information, piramide multi-scala, ottimizzazione (Nelder–Mead, Powell, …) |
| [`02-bag-of-visual-words`](02-bag-of-visual-words) | Classificazione di scene aeree (UC Merced) | SIFT, vocabolario con MiniBatchKMeans, istogrammi BoVW, SVM / Random Forest / Logistic Regression |
| [`03-cnn-scene-classification`](03-cnn-scene-classification) | Classificazione di scene aeree con CNN | Rete residuale custom in Keras, pre-training su AID, fine-tuning su UC Merced |

Ogni assignment ha un proprio README con la descrizione dei file e le istruzioni per l'esecuzione.

## Setup

Il progetto usa [uv](https://docs.astral.sh/uv/) e Python 3.13:

```bash
uv sync
```

Gli script vanno lanciati dalla cartella del singolo assignment, ad esempio:

```bash
cd 03-cnn-scene-classification
uv run python inference.py images/airplane.jpg
```

## Dataset

I dataset non sono inclusi nel repository:

- **AID** e **UC Merced Land Use** (assignment 2 e 3) vengono scaricati automaticamente tramite `kagglehub` al primo avvio.
- Il dataset dell'assignment 1 è stato fornito dal corso e va inserito in `01-image-registration/DATASET/` (vedi il README dell'assignment).
