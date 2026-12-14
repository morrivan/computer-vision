"""
training.py

Modulo con utilities per il training, la valutazione e il fine-tuning.

Contiene:
- get_callbacks: crea EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
- train_model: wrapper per model.fit()
- evaluate_on_validation: valuta su validation set (Accuracy, F1, Confusion Matrix)
- evaluate_on_test: valuta su test set (Accuracy, Precision, Recall, F1, Confusion Matrix)
- replace_classifier: sostituisce il layer Dense finale (per fine-tuning)
- setup_partial_finetuning: strategia di fine-tuning parziale
- setup_frozen_backbone_finetuning: strategia con backbone congelato
"""

# ------------------------------------------------------------------
# Import delle librerie
# ------------------------------------------------------------------
import tensorflow as tf
from keras import Model
from keras.layers import Dense
from sklearn.metrics import (
    classification_report, f1_score, confusion_matrix, accuracy_score,
    precision_score, recall_score
)
import numpy as np
from keras import callbacks as cb
import os


# ------------------------------------------------------------------
# Callbacks
# ------------------------------------------------------------------
def get_callbacks(model_path, patience):
    """
    Restituisce la lista dei callbacks per il training.
    
    I tre callbacks usati sono:
    1. EarlyStopping: ferma il training se la val_loss non migliora
    2. ModelCheckpoint: salva il modello alla migliore epoca
    3. ReduceLROnPlateau: riduce il learning rate se la val_loss si ferma
    
    Args:
        model_path: path dove salvare il modello migliore (.keras)
        patience: pazienza per EarlyStopping (epoche di tolleranza)
    
    Returns:
        list: lista di callbacks Keras
    """
    # Assicura che la directory esista
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    callback_list = [
        # EarlyStopping: ferma il training se la val_loss non migliora
        # restore_best_weights=True ripristina i pesi dell'epoca migliore
        cb.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        
        # ModelCheckpoint: salva il modello alla migliore epoca
        cb.ModelCheckpoint(
            filepath=model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        
        # ReduceLROnPlateau: riduce il LR se la val_loss si ferma
        # factor=0.5 -> dimezza il LR
        # patience dimezzata -> reagisce più velocemente di EarlyStopping
        cb.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    return callback_list


# ------------------------------------------------------------------
# Wrapper per il training
# ------------------------------------------------------------------
def train_model(model, ds_train, ds_val, epochs, callbacks, verbose=1):
    """
    Wrapper per il training del modello.
    
    Stampa informazioni sul dataset e avvia model.fit().
    
    Args:
        model: modello Keras da addestrare
        ds_train: tf.data.Dataset di training
        ds_val: tf.data.Dataset di validation
        epochs: numero massimo di epoche
        callbacks: lista di callbacks
        verbose: livello di verbosità per model.fit()
    
    Returns:
        History: oggetto con la storia del training (loss, accuracy, etc.)
    """
    print(f"\nInizio training per max {epochs} epoche...")
    print(f"Steps per epoca (train): {tf.data.experimental.cardinality(ds_train).numpy()}")
    print(f"Steps per epoca (val):   {tf.data.experimental.cardinality(ds_val).numpy()}")
    
    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose
    )
    
    print(f"\nTraining completato in {len(history.history['loss'])} epoche.")
    
    return history


# ------------------------------------------------------------------
# Valutazione sul validation set
# ------------------------------------------------------------------
def evaluate_on_validation(model, val_ds, class_names):
    """
    Valuta il modello sul validation set e calcola metriche.
    
    Metriche calcolate:
    - Accuracy
    - F1-score (macro)
    - Confusion Matrix
    - Classification report
    
    Args:
        model: modello Keras addestrato.
        val_ds: tf.data.Dataset di validation.
        class_names: lista dei nomi delle classi.
    
    Returns:
        dict con accuracy, f1_macro, confusion_matrix, y_true, y_pred.
    """
    y_true = []
    y_pred = []

    print("\nCalcolo predizioni sul validation set...")
    for images, labels in val_ds:
        logits = model.predict(images, verbose=0)
        preds = np.argmax(logits, axis=-1)
        y_pred.extend(preds)
        y_true.extend(labels.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Se le label sono in formato one-hot (multilabel-indicator), le converto in indici
    if y_true.ndim > 1 and y_true.shape[-1] > 1:
        y_true = np.argmax(y_true, axis=-1)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)

    print("\n" + "=" * 60)
    print("RISULTATI VALIDATION - UC MERCED")
    print("=" * 60)
    print(f"Accuracy:         {acc:.4f}")
    print(f"F1-score (macro): {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred,
                                target_names=class_names, digits=4))

    return {
        'accuracy': acc,
        'f1_macro': f1,
        'confusion_matrix': cm,
        'y_true': y_true,
        'y_pred': y_pred
    }


# ------------------------------------------------------------------
# Valutazione sul test set (metriche complete per l'assignment)
# ------------------------------------------------------------------
def evaluate_on_test(model, test_ds, class_names):
    """
    Valuta il modello sul test set e calcola tutte le metriche richieste.
    
    Metriche calcolate (come richiesto dall'assignment):
    - Accuracy
    - Precision (macro)
    - Recall (macro)
    - F1-score (macro)
    - Confusion Matrix
    - Classification report
    
    Il test set viene usato SOLO per il modello selezionato (vincitore
    della model selection basata sull'F1-score su validation).
    
    Args:
        model: modello Keras addestrato.
        test_ds: tf.data.Dataset di test.
        class_names: lista dei nomi delle classi.
    
    Returns:
        dict con accuracy, precision, recall, f1_macro, confusion_matrix, y_true, y_pred.
    """
    y_true = []
    y_pred = []

    print("\nCalcolo predizioni sul test set...")
    for images, labels in test_ds:
        logits = model.predict(images, verbose=0)
        preds = np.argmax(logits, axis=-1)
        y_pred.extend(preds)
        y_true.extend(labels.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if y_true.ndim > 1 and y_true.shape[-1] > 1:
        y_true = np.argmax(y_true, axis=-1)

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print("\n" + "=" * 60)
    print("RISULTATI TEST SET - UC MERCED")
    print("=" * 60)
    print(f"Accuracy:         {acc:.4f}")
    print(f"Precision (macro): {precision:.4f}")
    print(f"Recall (macro):    {recall:.4f}")
    print(f"F1-score (macro):  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred,
                                target_names=class_names, digits=4))

    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1_macro': f1,
        'confusion_matrix': cm,
        'y_true': y_true,
        'y_pred': y_pred
    }


# ------------------------------------------------------------------
# Sostituzione del classificatore (per fine-tuning)
# ------------------------------------------------------------------
def replace_classifier(model, num_classes):
    """
    Rimuove il classificatore finale del pre-training e ne aggiunge uno nuovo.
    
    Crea un nuovo modello funzionale prendendo l'input del vecchio layer
    di output e aggiungendo un nuovo Dense(num_classes).
    
    Args:
        model: modello Keras caricato.
        num_classes: numero di classi del nuovo dataset (es. 21 per UC Merced).
    
    Returns:
        tf.keras.Model: nuovo modello con l'ultimo layer Dense sostituito.
    """
    # L'input del vecchio layer di output diventa il punto di attacco
    x = model.layers[-1].input
    new_output = Dense(num_classes, name="predictions_ucm")(x)
    new_model = Model(inputs=model.input, outputs=new_output)
    return new_model


# ------------------------------------------------------------------
# Fine-tuning parziale
# ------------------------------------------------------------------
def setup_partial_finetuning(model, unfreeze_last_n_blocks=2):
    """
    Applica la strategia di fine-tuning parziale.
    
    Strategia:
    1. Congela TUTTO il modello.
    2. Sblocca gli ultimi N blocchi residuali.
    3. Sblocca tutto il classificatore finale (MLP) che viene dopo
       l'ultimo blocco residuale.
    
    Questa strategia è un compromesso tra:
    - congelare tutto (troppo rigido, non si adatta bene)
    - sbloccare tutto (rischio overfitting su dataset piccolo)
    
    Args:
        model: modello Keras con il nuovo classificatore.
        unfreeze_last_n_blocks: quanti blocchi residuali sbloccare (default: 2).
    
    Returns:
        tf.keras.Model: modello pronto per la compilazione.
    """
    # 1. Congela tutto (layer principali e sottolayer)
    for layer in model.layers:
        layer.trainable = False
        if hasattr(layer, 'layers'):
            for sublayer in layer.layers:
                sublayer.trainable = False

    # 2. Identifica i blocchi residuali (cerca per nome)
    residual_blocks = [
        layer for layer in model.layers
        if 'residual_block' in layer.name or 'resblock' in layer.name
    ]

    print(f"\nBlocchi residuali trovati: {[b.name for b in residual_blocks]}")

    # 3. Sblocca gli ultimi N blocchi residuali
    if residual_blocks and unfreeze_last_n_blocks > 0:
        blocks_to_unfreeze = residual_blocks[-unfreeze_last_n_blocks:]
        for block in blocks_to_unfreeze:
            print(f"  -> Sblocco blocco: {block.name}")
            block.trainable = True
            if hasattr(block, 'layers'):
                for sublayer in block.layers:
                    sublayer.trainable = True

    # 4. Sblocca tutto ciò che viene DOPO l'ultimo blocco residuale
    #    (classificatore finale MLP, compreso il nuovo Dense(21))
    if residual_blocks:
        last_unfrozen_block = residual_blocks[-unfreeze_last_n_blocks:][-1]
        last_block_idx = model.layers.index(last_unfrozen_block)

        for layer in model.layers[last_block_idx + 1:]:
            layer.trainable = True
            if hasattr(layer, 'layers'):
                for sublayer in layer.layers:
                    sublayer.trainable = True
    else:
        # Fallback: se non trova blocchi residuali, sblocca gli ultimi 10 layer
        print("  [WARN] Nessun blocco residuale trovato per nome. "
              "Fallback: sblocco ultimi 10 layer.")
        for layer in model.layers[-10:]:
            layer.trainable = True

    return model


# ------------------------------------------------------------------
# Fine-tuning con backbone congelato
# ------------------------------------------------------------------
def setup_frozen_backbone_finetuning(model):
    """
    Applica la strategia di fine-tuning con backbone completamente congelato.
    
    Strategia:
    1. Congela TUTTO il modello (blocchi residuali e sottolayer compresi).
    2. Sblocca SOLO il classificatore finale (MLP) che viene dopo
       l'ultimo blocco residuale.
    
    È la strategia più conservativa: usa le feature apprese su AID
    senza modificarle, addestrando solo il nuovo MLP su UC Merced.
    
    Args:
        model: modello Keras con il nuovo classificatore.
    
    Returns:
        tf.keras.Model: modello pronto per la compilazione.
    """
    # 1. Congela tutto
    for layer in model.layers:
        layer.trainable = False
        if hasattr(layer, 'layers'):
            for sublayer in layer.layers:
                sublayer.trainable = False

    # 2. Identifica l'ultimo blocco residuale
    residual_blocks = [
        layer for layer in model.layers
        if 'residual_block' in layer.name or 'resblock' in layer.name
    ]

    # 3. Sblocca tutto ciò che viene DOPO l'ultimo blocco residuale (MLP)
    if residual_blocks:
        last_block = residual_blocks[-1]
        last_block_idx = model.layers.index(last_block)

        for layer in model.layers[last_block_idx + 1:]:
            layer.trainable = True
            if hasattr(layer, 'layers'):
                for sublayer in layer.layers:
                    sublayer.trainable = True
        print(f"\nBackbone congelato. Sbloccato solo il classificatore dopo: {last_block.name}")
    else:
        # Fallback: se non trova blocchi residuali, sblocca gli ultimi 5 layer
        print("\n  [WARN] Nessun blocco residuale trovato per nome. "
              "Fallback: sblocco ultimi 5 layer (MLP).")
        for layer in model.layers[-5:]:
            layer.trainable = True

    return model
