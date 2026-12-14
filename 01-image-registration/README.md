# Informazioni

## Librerie richieste

Le uniche librerie richieste (oltre quelle già presenti nella libreria standard di python) per eseguire il codice sono:

- numpy
- matplotlib
- scipy
- opencv

## Files

I file presenti sono:

- `_my_types.py` — Definisce i tipi (`TypedDict`) usati in tutto il progetto per standardizzare le strutture dati (coppie di immagini, ground truth, risultati della registrazione).
- `funzioni.py` — Libreria principale: contiene le funzioni per la registrazione delle immagini (warping, calcolo della mutual information, ottimizzazione multi-scala e preprocessing).
- `object_loader.py` — Caricamento del dataset: legge le coppie di immagini dal filesystem, il ground truth dal CSV, ed esporta i risultati della grid search.
- `test_iperparametri.py` — Grid search sugli iperparametri (metodo di ottimizzazione e numero di bin) per trovare la configurazione migliore, riportando le metriche di errore. Esporta i risultati in `output/grid_search.csv`.
- `visualizza_risultati.py` — Visualizzazione interattiva che confronta la registrazione stimata con il ground truth tramite plot con mappe differenza e istogrammi congiunti.
- `esporta_immagini.py` — Esegue la registrazione su tutti i dataset (val e test) ed esporta le immagini allineate e le immagini differenza nelle cartelle `output/alligned` e `output/diff`.
- `verifica.py` — Applica la registrazione alle coppie di immagini nella cartella `verifica/` e visualizza/esporta i risultati nella cartella `output/verifica/`. File che serve per testare immagini non presenti nel dataset iniziale.
- `generazione_plot_immagine_.py` — Genera plot 2×2 con le immagini di riferimento/allineate e l'andamento della mutua informazione durante l'ottimizzazione multi-scala. Serve per esportare i plot da usare nella relazione.

## Verifica su immagini non presenti nel dataset iniziale

È possibile testare la registrazione su coppie di immagini non presenti nel dataset iniziale seguendo questi passaggi:

1. Creare una cartella chiamata `DATASET/verifica` nella directory principale del progetto (`verifica` deve trovarsi dentro la directory `DATASET` insieme alle cartelle `test` e `val`).
2. Al suo interno, creare una sottocartella per ogni coppia da verificare (stessa struttura usata per i set `val/` e `test/`).
3. Inserire le immagini nella rispettiva sottocartella, rinominandole con i suffissi:

- `_R` per l'immagine di **riferimento** (es. "immagine_R.png")
- `_T` per l'immagine da **registrare** (es. "immagine_T.png")

4. Eseguire il file `verifica.py`

Il risultato mostrerà l'**immagine registrata** (allineata) e l'**immagine differenza** per ogni coppia, oltre l'immagine di rifereimento su cui avere un confronto diretto. Entrambe le immagini verranno inoltre esportate nella cartella `output/verifica`.

## Dataset

Il dataset non è incluso nel repository perché è stato fornito dal corso. Gli script si aspettano questa struttura:

```
DATASET/
├── GT.csv
├── val/c1 … c8/   # coppie <nome>_R.png (riferimento) e <nome>_T.png (da registrare)
└── test/c1 … c8/
```
