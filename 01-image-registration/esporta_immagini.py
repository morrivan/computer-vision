from pathlib import Path

import cv2
import numpy as np

from funzioni import apply_preprocess, optimize_multiscale, warp_image
from object_loader import load_dataset, load_ground_truth

# --- Iperparametri scelti dopo la grid search ---
METHOD = "Nelder-Mead"
BINS = 64
LEVELS = 5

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

# Cartella radice di output; le sottocartelle per ogni split vengono create da esporta_split
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def esporta_split(dataset, gt, split_name: str):
    """Allinea tutte le coppie di uno split e salva su disco le immagini allineate e le differenze.

    Le immagini vengono esportate con il preprocessing applicato (blur gaussiano),
    poiché il preprocessing è parte integrante del pipeline di allineamento.

    Struttura di output:
        output/<split_name>/aligned/  →  <idx>_<nome>_aligned.png
        output/<split_name>/diff/     →  <idx>_<nome>_diff.png

    Args:
        dataset: lista di ImagePair dello split.
        gt: lista di GroundTruth corrispondente (non usata direttamente, mantenuta per implementazioni future).
        split_name: nome dello split ("val" o "test"), usato come nome della sottocartella.
    """
    dir_aligned = OUTPUT_DIR / split_name / "aligned"
    dir_diff = OUTPUT_DIR / split_name / "diff"
    dir_aligned.mkdir(parents=True, exist_ok=True)
    dir_diff.mkdir(parents=True, exist_ok=True)

    options = METHOD_OPTIONS[METHOD] or None

    for i, sample in enumerate(dataset):
        name = sample["name"]
        print(f"[{split_name}] {i + 1}/{len(dataset)} - {name}")

        # Converti in scala di grigi e applica preprocessing
        img_ref_gray = apply_preprocess(cv2.cvtColor(sample["reference"], cv2.COLOR_BGR2GRAY))
        img_mov_gray = apply_preprocess(cv2.cvtColor(sample["moving"], cv2.COLOR_BGR2GRAY))

        # Stima i parametri di allineamento tramite ottimizzazione multi-scala della MI
        tx, ty, theta = optimize_multiscale(img_ref_gray, img_mov_gray, BINS, METHOD, options, levels=LEVELS)

        # Applica la trasformazione stimata al moving
        img_aligned = warp_image(img_mov_gray, tx, ty, theta)

        # Differenza in valore assoluto: evidenzia le aree con errore residuo
        # (cast a int16 per evitare underflow prima di prendere il valore assoluto)
        diff = np.abs(img_ref_gray.astype(np.int16) - img_aligned.astype(np.int16)).astype(np.uint8)

        # Prefisso numerico a due cifre per mantenere l'ordinamento nei file manager
        prefix = f"{i + 1:02d}_"
        cv2.imwrite(str(dir_aligned / f"{prefix}{name}_aligned.png"), img_aligned)
        cv2.imwrite(str(dir_diff / f"{prefix}{name}_diff.png"), diff)


def main():
    # Carica entrambi gli split prima di avviare l'esportazione
    val_dataset = load_dataset("val")
    test_dataset = load_dataset("test")
    val_gt, test_gt = load_ground_truth()

    print(f"Esportazione in: {OUTPUT_DIR}\n")
    esporta_split(val_dataset, val_gt, "val")
    esporta_split(test_dataset, test_gt, "test")
    print("\nEsportazione completata.")


if __name__ == "__main__":
    main()
