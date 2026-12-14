# Assignment 3 — Classificazione di scene aeree con una CNN residuale

Classificazione di immagini aeree RGB nelle 21 classi di **UC Merced Land Use** con una rete convoluzionale residuale implementata da zero (blocco residuale custom, niente ResNet predefinite). Il testo completo della consegna è in [`testo-terzo-assignment.md`](testo-terzo-assignment.md).

Vengono confrontate due strategie:

1. **Pre-training su AID** (30 classi) seguito da **fine-tuning** su UC Merced
2. **Training da zero** direttamente su UC Merced

## File

- `config.py`: iperparametri, path dei modelli e seed per la riproducibilità.
- `neural_net.py`: definizione del `ResidualBlock` e della rete (`build_residual_cnn`).
- `data_loader.py`: download dei dataset tramite `kagglehub` e scoperta automatica delle immagini.
- `data_pipeline.py`: split stratificati e pipeline `tf.data` con preprocessing e data augmentation.
- `training.py`: callback, ciclo di addestramento e valutazione su validation/test.
- `pretrain.py` (o `main.py`): pre-training su AID.
- `fine_tune.py`: fine-tuning del modello pre-addestrato su UC Merced.
- `full_training.py`: addestramento da zero su UC Merced.
- `inference.py`: predizione (top-3) su una singola immagine.
- `plot.py`: grafici di loss/accuracy (salvati in `plots/`).

## Esecuzione

```bash
python pretrain.py        # 1. pre-training su AID
python fine_tune.py       # 2a. fine-tuning su UC Merced
python full_training.py   # 2b. training da zero su UC Merced
python inference.py images/airplane.jpg
```

I modelli addestrati (`models/*.keras`) non sono versionati: vanno rigenerati con gli script sopra.

## Risultati

| Pre-training (AID) | Fine-tuning (UC Merced) | Training da zero (UC Merced) |
|---|---|---|
| ![](plots/pretrain.png) | ![](plots/finetune_history.png) | ![](plots/full_train.png) |
