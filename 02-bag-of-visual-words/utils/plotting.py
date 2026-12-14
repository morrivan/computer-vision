import os
import numpy as np
import matplotlib.pyplot as plt

from config import RESET, ROSSO


def plot_confusion_matrix(cm, class_names, output_path=None,
                          title="Confusion Matrix", cmap="Blues", figsize=(14, 12)):
    """
    Genera e (opzionalmente) salva il plot della matrice di confusione.

    Args:
        cm: numpy.ndarray, matrice di confusione (shape NxN).
        class_names: list di str, nomi delle classi (ordine corrispondente a cm).
        output_path: str o None, path dove salvare l'immagine (es. "plots/cm.png").
        title: str, titolo del plot.
        cmap: str, colormap matplotlib.
        figsize: tuple, dimensioni figura.

    Returns:
        fig, ax: oggetti matplotlib Figure e Axes.
    """

    fig, ax = plt.subplots(figsize=figsize)

    # Plot matrice
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontsize=16, pad=20)

    # Colorbar
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.set_ylabel("Counts", rotation=-90, va="bottom", fontsize=12)

    # Assi
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)

    # Testo nelle celle (solo se la matrice non è troppo grande, es. <= 30 classi)
    if len(class_names) <= 30:
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                value = cm[i, j]
                color = "white" if value > thresh else "black"
                ax.text(j, i, f"{value}", ha="center", va="center",
                        color=color, fontsize=7)

    plt.tight_layout()

    # Salvataggio
    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"  {ROSSO}[PLOT]{RESET} Confusion matrix salvata in: {output_path}")

    return fig, ax
