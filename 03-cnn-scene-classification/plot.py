"""
plot.py

Modulo per la visualizzazione delle curve di training.

Plotta su 2 assi:
- Sinistra: Loss (training e validation)
- Destra: Accuracy (training e validation)

Aggiunge una retta verticale rossa tratteggiata che indica l'epoca
in cui il modello ha raggiunto la migliore performance (minima val_loss).
Questo corrisponde al punto in cui EarlyStopping ha ripristinato i pesi migliori.
"""

import os
import numpy as np
import matplotlib.pyplot as plt


def plot_history(history, save_path, title):
    """
    Plotta le curve di training/validation loss e accuracy,
    evidenziando con una retta verticale l'epoca del modello migliore
    (minima validation loss).
    
    Args:
        history: oggetto History restituito da model.fit()
        save_path: path dove salvare il plot (es. 'plots/pretrain.png')
        title: titolo descrittivo del training (es. 'Pre-Training', 'Fine-Tuning')
    """
    # Crea la directory se non esiste
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Crea 2 sottoplot affiancati
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Trova l'epoca con la validation loss minima (modello migliore)
    # EarlyStopping con restore_best_weights=True ripristina i pesi a questa epoca
    best_epoch = np.argmin(history.history['val_loss'])
    best_val_loss = history.history['val_loss'][best_epoch]

    # ------------------------------------------------------------------
    # Plot Loss (sinistra)
    # ------------------------------------------------------------------
    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Val Loss')
    # Retta verticale rossa all'epoca migliore
    axes[0].axvline(
        best_epoch,
        color='red',
        linestyle='--',
        alpha=0.7,
        label=f'Migliore (ep. {best_epoch})'
    )
    axes[0].set_title(f'Loss durante il {title}')
    axes[0].set_xlabel('Epoca')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ------------------------------------------------------------------
    # Plot Accuracy (destra)
    # ------------------------------------------------------------------
    axes[1].plot(history.history['accuracy'], label='Train Acc')
    axes[1].plot(history.history['val_accuracy'], label='Val Acc')
    # Retta verticale rossa all'epoca migliore
    axes[1].axvline(
        best_epoch,
        color='red',
        linestyle='--',
        alpha=0.7,
        label=f'Migliore (ep. {best_epoch})'
    )
    axes[1].set_title(f'Accuracy durante il {title}')
    axes[1].set_xlabel('Epoca')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Salva la figura
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Grafico salvato in: {save_path} (modello migliore all'epoca {best_epoch})")
