"""
fine_tune.py

Entry point per la prima strategia di addestramento:
"Pre-training su AID + Fine-tuning su UC Merced".

Il modello pre-addestrato viene caricato, il classificatore finale viene
sostituito con uno a 21 classi, e una parte del backbone viene sbloccata
per il fine-tuning parziale.

Strategia implementata:
- Sblocca gli ultimi 2 blocchi residuali
- Sblocca completamente il classificatore finale (MLP)
- Congela il resto del backbone

Al termine, il modello viene valutato su validation e test set.

Uso:
    python fine_tune.py
"""

# ------------------------------------------------------------------
# Import delle librerie
# ------------------------------------------------------------------
from keras.models import load_model
from keras.optimizers import Adam
from keras.losses import CategoricalCrossentropy

import tensorflow as tf

# ------------------------------------------------------------------
# Import dei moduli del progetto
# ------------------------------------------------------------------
from data_pipeline import get_fine_tuning_dataset
from training import evaluate_on_validation, get_callbacks, evaluate_on_test
from plot import plot_history
from config import (
    UCM_NUM_CLASSES, FINE_TUNE_EPOCHS, FINE_TUNE_LR,
    FINE_TUNE_PATIENCE, FINE_TUNE_MODEL_PATH
)

# Blocco residuale custom (necessario per il caricamento del modello)
from neural_net import ResidualBlock

# Funzioni per il setup del fine-tuning
from training import (
    setup_frozen_backbone_finetuning,
    setup_partial_finetuning,
    replace_classifier
)

# Path del plot
PLOT_PATH = "plots/finetune_history.png"


def fine_tune(skip=False):
    """
    Esegue il fine-tuning del modello pre-addestrato su UC Merced.
    
    Args:
        skip: se True, salta l'esecuzione.
    
    Flusso:
    1. Carica il modello pre-addestrato su AID
    2. Sostituisce il classificatore con uno a 21 classi
    3. Setup fine-tuning parziale (congela backbone, sblocca ultimi blocchi + MLP)
    4. Compila con learning rate basso (tipicamente 1e-4)
    5. Carica UC Merced (stesso split del full-training)
    6. Addestra con EarlyStopping
    7. Valuta su validation e test set
    """
    if skip == True:
        return

    # ------------------------------------------------------------------
    # 1. Caricamento del modello pre-addestrato
    # ------------------------------------------------------------------
    # Carica il modello addestrato su AID. Il custom_objects è necessario
    # per deserializzare il ResidualBlock custom.
    print(f"\n[1] Caricamento del modello pre-addestrato.")
    model_path = "models/final_model_pretrain.keras"
    model = load_model(
        model_path,
        custom_objects={"ResidualBlock": ResidualBlock}
    )

    # ------------------------------------------------------------------
    # 2. Sostituzione del classificatore
    # ------------------------------------------------------------------
    # Rimuove il layer Dense finale (30 classi AID) e ne aggiunge uno
    # nuovo con 21 classi (UC Merced), inizializzato da zero.
    print(f"\n[2] Sostituzione classificatore con {UCM_NUM_CLASSES} classi...")
    model = replace_classifier(model, UCM_NUM_CLASSES)

    # ------------------------------------------------------------------
    # 3. Setup fine-tuning parziale
    # ------------------------------------------------------------------
    # Strategia parziale: sblocca gli ultimi N blocchi residuali e il MLP.
    # Alternativa (commentata): setup_frozen_backbone_finetuning (congela tutto tranne MLP).
    print("\n[3] Setup fine-tuning parziale...")
    model = setup_partial_finetuning(model, unfreeze_last_n_blocks=2)
    # model = setup_frozen_backbone_finetuning(model)

    model.summary()

    # ------------------------------------------------------------------
    # 4. Compilazione
    # ------------------------------------------------------------------
    # Learning rate più basso rispetto al pre-training per evitare di
    # distruggere le feature già apprese durante il fine-tuning.
    print(f"\n[4] Compilazione modello (lr={FINE_TUNE_LR})...")
    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LR),
        loss=CategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    # ------------------------------------------------------------------
    # 5. Caricamento dataset UC Merced
    # ------------------------------------------------------------------
    # Usa lo stesso split stratificato del full-training (70/15/15)
    print("\n[5] Preparazione dataset UC Merced...")
    ds_train, ds_val, ds_test, num_classes, class_names = get_fine_tuning_dataset()

    print(f"Classi: {class_names}")
    print(f"Train steps: {tf.data.experimental.cardinality(ds_train).numpy()}")
    print(f"Val steps:   {tf.data.experimental.cardinality(ds_val).numpy()}")

    # Salva i nomi delle classi per l'inferenza
    import json
    import os
    os.makedirs("models", exist_ok=True)
    with open("models/class_names.json", "w") as f:
        json.dump(class_names, f)
    print("Nomi delle classi salvati in models/class_names.json")

    # ------------------------------------------------------------------
    # 6. Training
    # ------------------------------------------------------------------
    print("\n[6] Configurazione callbacks...")
    callbacks = get_callbacks("models/best_fine_tuned.keras", FINE_TUNE_PATIENCE)

    print(f"\n[7] Inizio fine-tuning (max {FINE_TUNE_EPOCHS} epoche)...")
    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"\nTraining completato in {len(history.history['loss'])} epoche.")

    # ------------------------------------------------------------------
    # 7. Salvataggio modello finale
    # ------------------------------------------------------------------
    model.save(FINE_TUNE_MODEL_PATH)
    print(f"Modello salvato in: {FINE_TUNE_MODEL_PATH}")

    # ------------------------------------------------------------------
    # 8. Plot
    # ------------------------------------------------------------------
    print("\n[8] Salvataggio plot...")
    plot_history(history, PLOT_PATH, title="Fine-Tuning")

    # ------------------------------------------------------------------
    # 9. Valutazione
    # ------------------------------------------------------------------
    print("\n[9] Valutazione sul validation set...")
    results_val = evaluate_on_validation(model, ds_val, class_names)

    print("\n[10] Valutazione sul test set...")
    results_test = evaluate_on_test(model, ds_test, class_names)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    fine_tune()
