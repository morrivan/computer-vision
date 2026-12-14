from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from object_loader import load_dataset
from funzioni import calcola_risultato_allineamento

# --- Iperparametri scelti dopo la grid search ---
METHOD = "Nelder-Mead"
BINS = 64
LEVELS = 5  # livelli della piramide gaussiana usata nell'ottimizzazione multi-scala

# Opzioni per ogni metodo di ottimizzazione
METHOD_OPTIONS = {
    "Powell": {},
    "Nelder-Mead": {
        "initial_simplex": np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 0.1]]),
        "xatol": 1e-5,
        "fatol": 1e-5,
        "maxiter": 10000,
        "adaptive": True,
    },
}

# Cartella di output per le immagini esportate
OUTPUT_VERIFICA = "output/verifica"


def _plot_coppia(r: dict) -> None:
    """Genera un plot per una singola coppia: reference | moving allineato | differenza."""
    nome = r["name"]
    tx, ty, theta = r["tx_st"], r["ty_st"], r["theta_st_deg"]
    mi = r["mi_st"]
    # Differenza, in valore assoluto, tra reference e moving allineato (idealmente nera se l'allineamento è perfetto)
    diff = cv2.absdiff(r["img_ref"], r["img_warped_st"])

    cmap = "gray"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(
        f"[{nome}]  |  Metodo: {METHOD}  |  Bins: {BINS}",
        fontsize=13,
        fontweight="bold",
    )

    axes[0].imshow(r["img_ref"], cmap=cmap)
    axes[0].set_title("Reference", fontsize=9)
    axes[0].axis("off")

    # Moving dopo la trasformazione stimata, con i parametri nell'intestazione
    axes[1].imshow(r["img_warped_st"], cmap=cmap)
    axes[1].set_title(
        f"Moving allineato\ntx={tx:.1f}  ty={ty:.1f}  θ={theta:.2f}°  MI={mi:.4f}",
        fontsize=9,
    )
    axes[1].axis("off")

    axes[2].imshow(diff, cmap=cmap, vmin=0, vmax=255)
    axes[2].set_title("|Ref - Allineato|", fontsize=9)
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()


def _plot_coppie(risultati: list[dict]) -> None:
    """Mostra il plot per ogni coppia nella lista dei risultati."""
    for r in risultati:
        _plot_coppia(r)


def _esporta(risultati: list[dict]) -> None:
    """
    Salva su disco, per ogni coppia, il moving allineato e l'immagine differenza.
    Ogni coppia viene salvata in una sottocartella dedicata dentro OUTPUT_VERIFICA.
    """
    output_root = Path(__file__).resolve().parent / OUTPUT_VERIFICA

    for r in risultati:
        # Crea la cartella output/verifica/<nome_coppia>/ se non esiste
        cartella = output_root / r["name"]
        cartella.mkdir(parents=True, exist_ok=True)

        # Salva il moving trasformato con i parametri stimati
        cv2.imwrite(str(cartella / "aligned.png"), r["img_warped_st"])

        # Salva la differenza assoluta per valutazione visiva dell'errore residuo
        diff = cv2.absdiff(r["img_ref"], r["img_warped_st"])
        cv2.imwrite(str(cartella / "diff.png"), diff)

        print(f"  {r['name']} -> {cartella}")


def main():
    # Carica le coppie del set di verifica (senza ground truth)
    coppie = load_dataset("verifica")
    if not coppie:
        print("Nessuna coppia trovata in DATASET/verifica.")
        return

    risultati = []
    for i, coppia in enumerate(coppie, 1):
        print(f"  [{i}/{len(coppie)}] {coppia['name']} ...", end=" ", flush=True)
        # Esegue l'allineamento e stampa i parametri stimati sulla stessa riga
        res = calcola_risultato_allineamento(coppia, METHOD, BINS, METHOD_OPTIONS[METHOD], levels=LEVELS)
        risultati.append({"name": coppia["name"], **res})
        print(
            f"tx={res['tx_st']:.1f}  ty={res['ty_st']:.1f}  θ={res['theta_st_deg']:.2f}°  MI={res['mi_st']:.4f}"
        )

    # Visualizza i risultati e poi esporta le immagini su disco
    _plot_coppie(risultati)

    print("\nEsportazione immagini...")
    _esporta(risultati)


if __name__ == "__main__":
    main()
