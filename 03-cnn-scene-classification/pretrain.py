"""
pretrain.py

Entry point per la fase di pre-training del modello su AID (Aerial Image Dataset).

Il modello viene addestrato con le 30 classi di AID per apprendere feature
visuali generali trasferibili al dataset UC Merced.

Al termine dell'addestramento, il modello con i pesi migliori viene salvato
in 'models/final_model_pretrain.keras'.

Uso:
    python pretrain.py
"""

# ------------------------------------------------------------------
# Import dei moduli del progetto
# ------------------------------------------------------------------
# Architettura della rete (blocco residuale + CNN)
from neural_net import build_residual_cnn

# Callbacks (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau)
from training import get_callbacks

# Pipeline tf.data.Dataset per AID
from data_pipeline import get_pretrain_dataset

# Wrapper per il training
from training import train_model

# Plot delle curve di training
from plot import plot_history

# Ottimizzatore e funzione di loss
from keras.optimizers import Adam
from keras.losses import CategoricalCrossentropy

# Configurazioni centralizzate (iperparametri, path, seed)
from config import (
    PRETRAIN_LR, FILTER_LIST, IMAGE_SIZE,
    AID_NUM_CLASSES, PRETRAIN_PATIENCE, PRETRAIN_EPOCH,
    PRETRAIN_MODEL_PATH
)


def pretrain(skip=False):
    """
    Esegue la fase di pre-training su AID.
    
    Args:
        skip: se True, salta l'esecuzione (utile per script orchestrati).
    
    Flusso:
    1. Costruisce il modello con 30 classi (AID)
    2. Compila con Adam + CategoricalCrossentropy (from_logits=True)
    3. Carica il dataset AID (70% train / 30% val)
    4. Addestra con EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    5. Salva il modello migliore in PRETRAIN_MODEL_PATH
    6. Plotta le curve di loss e accuracy
    """
    # Se skip=True, non esegue nulla (utile in pipeline orchestrate)
    if skip == True:
        return

    # ------------------------------------------------------------------
    # 1. Costruzione del modello
    # ------------------------------------------------------------------
    # Crea la CNN residuale con architettura configurata in config.py.
    # Il modello ha 30 classi in output (dataset AID).
    model = build_residual_cnn(IMAGE_SIZE, AID_NUM_CLASSES, filters_list=FILTER_LIST)
    model.summary()

    # ------------------------------------------------------------------
    # 2. Compilazione
    # ------------------------------------------------------------------
    # Adam con learning rate specifico per il pre-training.
    # CategoricalCrossentropy(from_logits=True) -> calcola la loss sui logit
    # (più numericamente stabile della softmax esplicita).
    model.compile(
        optimizer=Adam(learning_rate=PRETRAIN_LR),
        loss=CategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    # ------------------------------------------------------------------
    # 3. Caricamento dataset
    # ------------------------------------------------------------------
    train_ds, val_ds, num_classes, class_names = get_pretrain_dataset()
    print(f"num_classes: {num_classes}")

    # ------------------------------------------------------------------
    # 4. Training
    # ------------------------------------------------------------------
    # Callbacks:
    # - EarlyStopping: ferma se val_loss non migliora dopo 'patience' epoche
    # - ModelCheckpoint: salva il modello alla migliore epoca
    # - ReduceLROnPlateau: riduce il learning rate se la loss si blocca
    callbacks_list = get_callbacks("models/best_pretrain.keras", patience=PRETRAIN_PATIENCE)
    history = train_model(model, train_ds, val_ds, epochs=PRETRAIN_EPOCH, callbacks=callbacks_list)

    # ------------------------------------------------------------------
    # 5. Salvataggio modello finale
    # ------------------------------------------------------------------
    # EarlyStopping con restore_best_weights=True ha già ripristinato
    # i pesi migliori nel modello. Salviamo lo stato finale.
    model.save(PRETRAIN_MODEL_PATH)
    print(f"Modello salvato in: {PRETRAIN_MODEL_PATH}")

    # ------------------------------------------------------------------
    # 6. Plot delle curve
    # ------------------------------------------------------------------
    plot_history(history, "plots/pretrain.png", title="Pre-Training")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    pretrain()
