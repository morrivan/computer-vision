import cv2
import numpy as np
import matplotlib.pyplot as plt

from object_loader import load_dataset, load_ground_truth
from funzioni import calcola_risultato_allineamento_con_gt, hist_cong

# --- Iperparametri da visualizzare ---
METHOD = "Nelder-Mead"  # "Powell" | "Nelder-Mead" | "BFGS"
BINS = 64  # 64 | 128 | 256

# Opzioni per ogni metodo di ottimizzazione (stesse usate nella grid search)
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


def plot_coppia(sample, gt, method, bins):
    """
    Visualizza i risultati di allineamento per una coppia (reference, moving).

    Mostra un pannello 2x4 con:
      - Riga 0: immagine reference, moving originale, moving stimato, moving GT
      - Riga 1: immagine differenza |ref - stimato|, istogrammi congiunti per le
                tre coppie (ref/mov originale, ref/mov stimato, ref/mov GT)

    Stampa anche a console un confronto numerico tra parametri stimati e GT.
    """
    res = calcola_risultato_allineamento_con_gt(sample, gt, method, bins, METHOD_OPTIONS[method], levels=5)

    # Estrae i parametri stimati e GT per comodità
    tx, ty = res["tx_st"], res["ty_st"]
    theta = np.radians(res["theta_st_deg"])
    tx_gt, ty_gt = res["tx_gt"], res["ty_gt"]
    theta_gt = np.radians(res["theta_gt_deg"])

    # Immagini in scala di grigi: originali e versioni trasformate
    img_ref_gray = res["img_ref"]
    img_mov_gray = res["img_mov"]
    img_warped_st = res["img_warped_st"]  # moving trasformato con i parametri stimati
    img_warped_gt = res["img_warped_gt"]  # moving trasformato con i parametri GT
    mi_st = res["mi_st"]
    mi_gt = res["mi_gt"]

    # Stampa a console il confronto numerico stimato vs GT
    print(f"\n{'=' * 50}")
    print(f"Coppia: {sample['name']}  |  Metodo: {method}  |  Bins: {bins}")
    print(f"{'=' * 50}")
    print(f"{'':12s} {'tx':>8s} {'ty':>8s} {'θ (°)':>10s} {'MI':>10s}")
    print(f"{'Stimato':<12s} {tx:>8.2f} {ty:>8.2f} {res['theta_st_deg']:>10.3f} {mi_st:>10.4f}")
    print(f"{'GT':<12s} {tx_gt:>8.2f} {ty_gt:>8.2f} {res['theta_gt_deg']:>10.3f} {mi_gt:>10.4f}")
    print(f"{'Errore':<12s} {abs(tx - tx_gt):>8.2f} {abs(ty - ty_gt):>8.2f} {res['err_theta_deg']:>10.3f}")
    print(f"  err_trasl = {res['err_trasl']:.3f} px")

    # Istogrammi congiunti in scala logaritmica per migliorare la leggibilità
    # (log1p evita log(0) e schiaccia i picchi dominanti)
    hist_mov = np.log1p(hist_cong(img_ref_gray, img_mov_gray, bins=bins))
    hist_st = np.log1p(hist_cong(img_ref_gray, img_warped_st, bins=bins))
    hist_gt = np.log1p(hist_cong(img_ref_gray, img_warped_gt, bins=bins))

    # Layout: 2 righe × 4 colonne
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle(
        f"Coppia: {sample['name']}   |   Metodo: {method}   |   Bins: {bins}\n"
        f"Stimato:  tx={tx:.1f}  ty={ty:.1f}  θ={np.degrees(theta):.2f}°   MI={mi_st:.4f}\n"
        f"GT:       tx={tx_gt:.1f}  ty={ty_gt:.1f}  θ={np.degrees(theta_gt):.2f}°   MI={mi_gt:.4f}",
        fontsize=10,
    )

    cmap = "gray"

    # Riga 0: immagini (reference, moving originale, moving stimato, moving GT)
    axes[0, 0].imshow(img_ref_gray, cmap=cmap)
    axes[0, 0].set_title("Reference")
    axes[0, 1].imshow(img_mov_gray, cmap=cmap)
    axes[0, 1].set_title("Moving (originale)")
    axes[0, 2].imshow(img_warped_st, cmap=cmap)
    axes[0, 2].set_title("Moving (stimato)")
    axes[0, 3].imshow(img_warped_gt, cmap=cmap)
    axes[0, 3].set_title("Moving (GT)")

    # Riga 1: differenza assoluta ref/stimato + istogrammi congiunti
    diff = cv2.absdiff(img_ref_gray, img_warped_st)  # pixel-wise |ref - stimato|
    axes[1, 0].imshow(diff, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("|Ref - Stimato|")

    axes[1, 1].imshow(hist_mov, origin="lower", cmap="hot", aspect="auto")
    axes[1, 1].set_title("Istogramma: ref vs moving")
    axes[1, 1].set_xlabel("Moving")
    axes[1, 1].set_ylabel("Ref")

    axes[1, 2].imshow(hist_st, origin="lower", cmap="hot", aspect="auto")
    axes[1, 2].set_title("Istogramma: ref vs stimato")
    axes[1, 2].set_xlabel("Moving stimato")
    axes[1, 2].set_ylabel("Ref")

    axes[1, 3].imshow(hist_gt, origin="lower", cmap="hot", aspect="auto")
    axes[1, 3].set_title("Istogramma: ref vs GT")
    axes[1, 3].set_xlabel("Moving GT")
    axes[1, 3].set_ylabel("Ref")

    # Rimuove i tick dagli assi per una visualizzazione più pulita
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.show()


def main():
    # Carica entrambi gli split in anticipo per evitare reload dopo la scelta utente
    val_dataset = load_dataset("val")
    test_dataset = load_dataset("test")
    val_gt, test_gt = load_ground_truth()

    # Scelta interattiva dello split
    split = input("Dataset da visualizzare [val/test] (invio = val): ").strip().lower()
    if split == "test":
        dataset, gt = test_dataset, test_gt
    else:
        dataset, gt = val_dataset, val_gt

    # Mostra l'elenco delle coppie disponibili
    for i, sample in enumerate(dataset):
        print(f"[{i}] {sample['name']}")

    scelta = input("\nIndice coppia da visualizzare (invio = tutte): ").strip()

    # Visualizza la singola coppia scelta o tutte in sequenza
    if scelta == "":
        indices = range(len(dataset))
    else:
        indices = [int(scelta)]

    for i in indices:
        plot_coppia(dataset[i], gt[i], METHOD, BINS)


if __name__ == "__main__":
    main()
