from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

from funzioni import apply_preprocess, build_pyramid, hist_cong, mutual_information, warp_image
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

# Cartella radice di output; le sottocartelle vengono create da genera_plot
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def optimize_multiscale_tracked(img_ref, img_mov, bins, method, options, levels=3):
    """Variante di optimize_multiscale che traccia l'andamento della MI ad ogni iterazione.

    La MI viene calcolata sempre sull'immagine a piena risoluzione (non sulla scala corrente),
    in modo che i valori nel grafico siano confrontabili tra livelli diversi e coerenti
    con la MI riportata negli altri script dopo l'ottimizzazione.

    Returns:
        params: array [tx, ty, theta] con i parametri ottimizzati.
        mi_history: lista di tuple (scale_index, mi_full_res) — una per ogni iterazione.
        delimitatori_multiscala: lista di indici globali di iterazione in cui inizia ogni scala.
    """
    mi_history: list[tuple[int, float]] = []  # (indice_scala, MI a piena risoluzione)
    delimitatori_multiscala: list[int] = []  # iterazione globale di inizio di ogni scala

    pyr_ref = build_pyramid(img_ref, levels)
    pyr_mov = build_pyramid(img_mov, levels)

    params = np.array([0.0, 0.0, 0.0])

    for scale, (ref_s, mov_s) in enumerate(zip(reversed(pyr_ref), reversed(pyr_mov))):
        # Fattore di scala per convertire traslazioni dalla scala corrente alla piena risoluzione
        factor = 2 ** (levels - 1 - scale)

        # Scala i parametri di traslazione al livello corrente
        params_s = params.copy()
        params_s[0] /= factor
        params_s[1] /= factor

        # Ricostruisce initial_simplex adattato alla scala corrente (solo Nelder-Mead)
        opts = {k: v for k, v in (options or {}).items() if k != "initial_simplex"}
        if "initial_simplex" in (options or {}):
            offsets = np.array([[10 / factor, 0, 0], [0, 10 / factor, 0], [0, 0, 0.1]])
            opts["initial_simplex"] = np.vstack([params_s, params_s + offsets])

        # Funzione obiettivo: minimizza -MI sull'immagine alla scala corrente
        def objective(p, ref_s=ref_s, mov_s=mov_s):
            return -mutual_information(ref_s, warp_image(mov_s, p[0], p[1], p[2]), bins=bins)

        # Callback chiamata da scipy ad ogni iterazione: registra la MI a piena risoluzione.
        # I parametri p sono alla scala corrente, quindi vengono riportati alla scala originale
        # prima di calcolare la MI sull'immagine non ridotta. (generata tramite ausilio di llm)
        def callback(p, factor=factor):
            tx_full = p[0] * factor
            ty_full = p[1] * factor
            mi = mutual_information(img_ref, warp_image(img_mov, tx_full, ty_full, p[2]), bins=bins)
            mi_history.append((scale, mi))

        # Segna l'iterazione globale corrente come inizio di questa scala;
        # verrà usato per disegnare le linee verticali nel grafico
        delimitatori_multiscala.append(len(mi_history))

        result = optimize.minimize(
            objective,
            x0=params_s,
            method=method,
            callback=callback,
            options=opts if opts else None,
        )

        # Riporta i parametri trovati alla scala originale per il livello successivo
        params = result.x.copy()
        params[0] *= factor
        params[1] *= factor

    return params, mi_history, delimitatori_multiscala


def genera_plot(sample, output_path: Path):
    """Genera e salva un pannello 2×2 per una coppia di immagini:

    [0,0] Immagine reference
    [0,1] Moving allineata con i parametri stimati
    [1,0] Istogramma congiunto ref vs stimato (scala log)
    [1,1] Andamento della MI per iterazione, con linee verticali che separano i livelli

    Args:
        sample: ImagePair con campi "reference" e "moving" (BGR).
        output_path: percorso completo del file PNG da salvare.
    """
    img_ref_gray = apply_preprocess(cv2.cvtColor(sample["reference"], cv2.COLOR_BGR2GRAY))
    img_mov_gray = apply_preprocess(cv2.cvtColor(sample["moving"], cv2.COLOR_BGR2GRAY))

    options = METHOD_OPTIONS[METHOD] if METHOD_OPTIONS[METHOD] else None
    params, mi_history, delim_multiscala = optimize_multiscale_tracked(
        img_ref_gray, img_mov_gray, BINS, METHOD, options, levels=LEVELS
    )
    tx, ty, theta = params

    img_aligned = warp_image(img_mov_gray, tx, ty, theta)

    # Istogramma congiunto in scala logaritmica per schiacciare i picchi dominanti
    hist_log = np.log1p(hist_cong(img_ref_gray, img_aligned, bins=BINS))

    # Sequenza di valori MI e indici di iterazione per il grafico
    mi_values = [v for _, v in mi_history]
    iterations = list(range(1, len(mi_values) + 1))

    # --- Pannello 2×2 ---
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    fig.suptitle(
        f"{sample['name']}  |  {METHOD}  |  bins={BINS}\n"
        f"tx={tx:.1f}  ty={ty:.1f}  θ={np.degrees(theta):.2f}°",
        fontsize=11,
    )

    # [0,0] Immagine reference
    axes[0, 0].imshow(img_ref_gray, cmap="gray")
    axes[0, 0].set_title("Reference")
    axes[0, 0].axis("off")

    # [0,1] Moving allineata con i parametri stimati
    axes[0, 1].imshow(img_aligned, cmap="gray")
    axes[0, 1].set_title("Moving stimata (allineata)")
    axes[0, 1].axis("off")

    # [1,0] Istogramma congiunto (diagonale pronunciata = buon allineamento)
    axes[1, 0].imshow(hist_log, origin="lower", cmap="hot", aspect="auto")
    axes[1, 0].set_title("Istogramma congiunto (ref vs stimato)")
    axes[1, 0].set_xlabel("Moving stimato")
    axes[1, 0].set_ylabel("Reference")
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])

    # [1,1] Andamento MI: linee rosse tratteggiate segnano il cambio di scala
    axes[1, 1].plot(iterations, mi_values, linewidth=1.2)
    for delim in delim_multiscala[1:]:  # salta il primo (scala 0, iterazione 0)
        axes[1, 1].axvline(x=delim + 1, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
    axes[1, 1].set_title("Andamento mutua informazione")
    axes[1, 1].set_xlabel("Iterazione")
    axes[1, 1].set_ylabel("MI")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    # Salva il plot su disco e chiude la figura per liberare memoria
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvato: {output_path}")


def main():
    # Carica entrambi gli split in anticipo per evitare reload dopo la scelta utente
    val_dataset = load_dataset("val")
    test_dataset = load_dataset("test")
    val_gt, test_gt = load_ground_truth()

    # Scelta interattiva dello split
    split = input("Dataset [val/test] (invio = val): ").strip().lower()
    dataset = test_dataset if split == "test" else val_dataset
    split_name = "test" if split == "test" else "val"

    # Mostra l'elenco delle coppie disponibili
    for i, s in enumerate(dataset):
        print(f"[{i}] {s['name']}")

    scelta = input("\nIndice coppia (invio = tutte): ").strip()
    indices = range(len(dataset)) if scelta == "" else [int(scelta)]

    out_dir = OUTPUT_DIR / split_name / "plot_griglia"

    for i in indices:
        sample = dataset[i]
        print(f"\n[{split_name}] {i + 1}/{len(dataset)} - {sample['name']}")
        out_path = out_dir / f"{i + 1:02d}_{sample['name']}_griglia.png"
        genera_plot(sample, out_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
