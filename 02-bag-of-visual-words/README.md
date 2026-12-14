# Informazioni

## Librerie richieste

Le uniche librerie richieste (oltre quelle già presenti nella libreria standard di python) per eseguire il codice sono:

- numpy
- matplotlib
- opencv
- joblib
- tqdm
- scikit-learn
- kagglehub

## Files

I file presenti sono:

- `training.py` — Script principale: scarica i dataset, costruisce il vocabolario, genera gli istogrammi BoVW e addestra i classificatori tramite grid search e 3-fold cross-validation. Produce le matrici di confusione e salva i modelli su disco.
- `predict.py` — Script per l'inferenza su nuove immagini: carica il vocabolario e il classificatore migliore salvati su disco, estrae i descrittori SIFT, costruisce l'istogramma BoVW e predice la classe di ogni immagine nella cartella `data/test_images`.
- `config.py` — File di configurazione globale: contiene i parametri principali (K, MAX_FEATURES, RANDOM_STATE, descrittori da testare, griglie degli iperparametri per la grid search).
- `utils/dataset.py` — Funzioni per il caricamento lazy delle immagini dal filesystem tramite generatori, per evitare di sovraccaricare la memoria.
- `utils/features.py` — Funzioni per l'estrazione dei descrittori locali (SIFT/ORB), la normalizzazione L2 e la costruzione degli istogrammi BoVW. Include caching su disco per evitare ricalcoli.
- `utils/vocabulary.py` — Funzioni per l'addestramento del vocabolario di visual words MiniBatchKMeans, con caching su disco tramite joblib.
- `utils/classification.py` — Funzioni per l'addestramento e la valutazione dei classificatori (SVM RBF, Random Forest, Logistic Regression) tramite 3-fold cross-validation stratificata con tuning degli iperparametri.
- `utils/results_logger.py` — Funzioni per il salvataggio e la formattazione dei risultati degli esperimenti (metriche per ogni combinazione di K e classificatore).
- `utils/plotting.py` — Funzioni per la generazione e il salvataggio delle matrici di confusione.
- `utils/best_model_manager.py` — Funzioni per il tracciamento e il salvataggio del miglior modello trovato durante la grid search, sulla base dell'F1-score.

## Inferenza su immagini

È possibile fare inferenza su immagini mai viste seguendo questi passaggi:

1. Creare una cartella chiamata `data/test_images` nella directory principale del progetto.
2. Al suo interno, inserire tutte le immagini di cui si vuole fare inferenza. Per semplicità, conviene rinominarle con un nome che permette di riconoscerle facilmente
3. Eseguire il file `predict.py`
4. Nella console verrano mostrate i nomi delle immagini e la relativa predizione.
