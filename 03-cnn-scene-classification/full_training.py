"""
full_training.py

Entry point per la seconda strategia di addestramento:
"Training from scratch" esclusivamente sul dataset UC Merced.

Il modello viene inizializzato con pesi random e addestrato solo
sul dataset target, usando lo stesso split stratificato (70/15/15)
che viene usato anche per il fine-tuning.

Al termine, il modello migliore viene salvato e valutato su
validation e test set.

Uso:
    python full_training.py
"""

# ------------------------------------------------------------------
# Import dei moduli del progetto
# ------------------------------------------------------------------
from neural_net import build_residual_cnn
from training import get_callbacks, train_model, evaluate_on_validation, evaluate_on_test
from data_pipeline import get_fine_tuning_dataset
from plot import plot_history

from keras.optimizers import Adam
from keras.losses import CategoricalCrossentropy

from config import (
    FILTER_LIST, IMAGE_SIZE, UCM_NUM_CLASSES,
    FULL_TRAIN_PATIENCE, FULL_TRAIN_LR, FULL_TRAIN_EPOCHS,
    FULL_TRAIN_MODEL_PATH
)


def full_training(skip=False):
    """
    Esegue il training from scratch su UC Merced.
    
    Args:
        skip: se True, salta l'esecuzione.
    
    Flusso:
    1. Costruisce il modello da zero (pesi random)
    2. Compila con Adam + CategoricalCrossentropy
    3. Carica UC Merced (70% train / 15% val / 15% test)
    4. Salva i nomi delle classi in JSON per l'inferenza
    5. Addestra con EarlyStopping
    6. Salva il modello migliore
    7. Valuta su validation e test set
    """
    if skip == True:
        return

    # ------------------------------------------------------------------
    # 1. Costruzione del modello (pesi random)
    # ------------------------------------------------------------------
    # Stessa architettura usata per il pre-training, ma con 21 classi
    # in output (UC Merced) e pesi inizializzati da zero.
    model = build_residual_cnn(IMAGE_SIZE, UCM_NUM_CLASSES, filters_list=FILTER_LIST)
    model.summary()

    # ------------------------------------------------------------------
    # 2. Compilazione
    # ------------------------------------------------------------------
    model.compile(
        optimizer=Adam(learning_rate=FULL_TRAIN_LR),
        loss=CategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"]
    )

    # ------------------------------------------------------------------
    # 3. Caricamento dataset UC Merced
    # ------------------------------------------------------------------
    ds_train, ds_val, ds_test, num_classes, class_names = get_fine_tuning_dataset()

    # ------------------------------------------------------------------
    # 4. Salvataggio nomi delle classi
    # ------------------------------------------------------------------
    # I nomi delle classi vengono salvati in un file JSON per poterli
    # usare durante l'inferenza (mappare l'indice numerico al nome).
    import json
    import os
    os.makedirs("models", exist_ok=True)
    with open("models/class_names.json", "w") as f:
        json.dump(class_names, f)
    print("Nomi delle classi salvati in models/class_names.json")

    # ------------------------------------------------------------------
    # 5. Training
    # ------------------------------------------------------------------
    callbacks_list = get_callbacks("models/best_full_train.keras", patience=FULL_TRAIN_PATIENCE)
    history = train_model(model, ds_train, ds_val, epochs=FULL_TRAIN_EPOCHS, callbacks=callbacks_list)

    # ------------------------------------------------------------------
    # 6. Salvataggio modello finale
    # ------------------------------------------------------------------
    # EarlyStopping ha già ripristinato i pesi migliori.
    model.save(FULL_TRAIN_MODEL_PATH)
    print(f"Modello salvato in: {FULL_TRAIN_MODEL_PATH}")

    # ------------------------------------------------------------------
    # 7. Plot delle curve
    # ------------------------------------------------------------------
    plot_history(history, "plots/full_train.png", title="Full Train di UCM")

    # ------------------------------------------------------------------
    # 8. Valutazione
    # ------------------------------------------------------------------
    # Valutazione sul validation set (per confrontare con il fine-tuning)
    print("\n[9] Valutazione sul validation set...")
    results_val = evaluate_on_validation(model, ds_val, class_names)

    # Valutazione sul test set (solo per il modello selezionato)
    print("\n[10] Valutazione sul test set...")
    results_test = evaluate_on_test(model, ds_test, class_names)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    full_training()
