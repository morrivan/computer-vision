import numpy as np

from _my_types import GroundTruth, ImagePair
from object_loader import load_dataset, load_ground_truth, save_grid_search_csv
from funzioni import calcola_risultato_allineamento_con_gt

# Metodi di ottimizzazione da confrontare nella grid search
METHODS = ["Powell", "Nelder-Mead", "BFGS"]

# Numero di bin dell'istogramma per la stima della mutual information
BINS_LIST = [64, 128, 256]

# Opzioni specifiche per ciascun metodo di ottimizzazione:
# - Powell e BFGS usano le impostazioni di default di scipy
# - Nelder-Mead richiede configurazione esplicita perché lavora su parametri con scale molto diverse
#   (traslazione in pixel vs rotazione in radianti), il che causa problemi di convergenza con i default
#
# Opzioni Nelder-Mead:
#   initial_simplex : simplesso iniziale (N+1 punti per N parametri).
#                     Senza di esso l'algoritmo resterebbe bloccato nel punto di partenza.
#   xatol           : soglia di convergenza sulla variazione dei vertici del simplesso.
#   fatol           : soglia di convergenza sulla variazione del valore della funzione obiettivo.
#   maxiter         : numero massimo di iterazioni (default scipy = N*200, qui alzato a 10000).
#   adaptive        : adatta automaticamente i coefficienti interni in base alla scala dei parametri.
METHOD_OPTIONS = {
    "Powell": {},
    "Nelder-Mead": {
        "initial_simplex": np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 0.1]]),
        "xatol": 1e-5,
        "fatol": 1e-5,
        "maxiter": 10000,
        "adaptive": True,
    },
    "BFGS": {},
}


def grid_search(val_dataset: list[ImagePair], val_gt: list[GroundTruth]):
    """
    Esegue una grid search su tutte le combinazioni (metodo, bins) e
    restituisce i risultati di allineamento per ogni immagine del validation set.

    Returns:
        dict con chiavi (method, bins) e valori lista di RegistrationResult (uno per immagine).
    """
    results = {}

    for method in METHODS:
        for bins in BINS_LIST:
            key = (method, bins)
            # Stampa intestazione per la combinazione corrente di metodo e bins
            print(f"\n--- Metodo: {method}, Bins: {bins} ---")
            print(
                f"{'Img':<5} {'tx_st':>7} {'ty_st':>7} {'θ_st':>8} | {'tx_gt':>7} {'ty_gt':>7} {'θ_gt':>8} | {'MI_st':>8} {'MI_gt':>8} | {'Err_trasl':>10} {'Err_θ':>8}"
            )
            print("-" * 100)

            # Lista per memorizzare i risultati di allineamento per tutte le immagini del validation set
            rows = []

            # Per ogni immagine del validation set, calcola il risultato di allineamento
            # confrontandolo con il ground truth corrispondente
            for i, sample in enumerate(val_dataset):
                result = calcola_risultato_allineamento_con_gt(
                    sample, val_gt[i], method, bins, METHOD_OPTIONS[method]
                )

                # stampa i risultati per l'immagine corrente in un formato tabellare (formattato con python)
                print(
                    f"{i + 1:<5} {result['tx_st']:>7.2f} {result['ty_st']:>7.2f} {result['theta_st_deg']:>8.3f} | "
                    f"{result['tx_gt']:>7.2f} {result['ty_gt']:>7.2f} {result['theta_gt_deg']:>8.3f} | "
                    f"{result['mi_st']:>8.4f} {result['mi_gt']:>8.4f} | "
                    f"{result['err_trasl']:>10.3f} {result['err_theta_deg']:>8.3f}"
                )

                rows.append(result)

            # aggiunge i risultati di tutte le immagini per la combinazione (method, bins) al dizionario dei risultati
            results[key] = rows

    return results


def print_summary(results):
    """Stampa un riepilogo delle statistiche di errore per ogni combinazione (metodo, bins)
    e indica la combinazione con lo score migliore."""
    col = 14
    header = (
        f"{'Metodo':<14} {'Bins':>6} | "
        f"{'Err trasl medio':>{col}} {'Err θ medio':>{col}} "
        f"{'RMSE trasl':>{col}} {'RMSE θ':>{col}} "
        f"{'Err trasl max':>{col}} {'Err θ max':>{col}}"
    )
    sep = "=" * len(header)
    print(f"\n\n{sep}")
    print("RIEPILOGO GRID SEARCH")
    print(f"{sep}")
    print(header)
    print(sep)

    # Tiene traccia della combinazione con il punteggio complessivo migliore
    best_key: tuple = ("", 0)
    best_score = float("inf")

    for (method, bins), rows in results.items():
        # Raccoglie gli errori di traslazione e rotazione per tutte le immagini
        trasl_vals = [r["err_trasl"] for r in rows]
        theta_vals = [r["err_theta_deg"] for r in rows]

        # Statistiche di errore: media, RMSE e massimo
        mean_trasl = np.mean(trasl_vals)
        mean_theta = np.mean(theta_vals)
        rmse_trasl = np.sqrt(np.mean(np.square(trasl_vals)))
        rmse_theta = np.sqrt(np.mean(np.square(theta_vals)))
        max_trasl = np.max(trasl_vals)
        max_theta = np.max(theta_vals)

        # Score = somma delle medie degli errori (pesi uguali per traslazione e rotazione)
        # È il nostro criterio per identificare la combinazione migliore, ma si possono usare anche altri criteri (es. RMSE o una media pesata)
        score = mean_trasl + mean_theta
        if score < best_score:
            best_score, best_key = score, (method, bins)

        print(
            f"{method:<14} {bins:>6} | "
            f"{mean_trasl:{col}.3f} {mean_theta:{col}.3f} "
            f"{rmse_trasl:{col}.3f} {rmse_theta:{col}.3f} "
            f"{max_trasl:{col}.3f} {max_theta:{col}.3f}"
        )

    print(sep)
    print(f"Miglior combinazione: metodo={best_key[0]}, bins={best_key[1]}  (score={best_score:.3f})\n")


def main(split: str = "val"):
    if split not in ("val", "test"):
        print(f"Errore: split non valido '{split}'. Usa 'val' o 'test'.")
        return

    try:
        dataset = load_dataset(split)
        val_gt, test_gt = load_ground_truth()
    except FileNotFoundError as e:
        print(f"Errore: dataset o file GT non trovato.\n  {e}")
        return
    except ValueError as e:
        print(f"Errore nei dati del dataset.\n  {e}")
        return

    # Seleziona le ground truth corrispondenti allo split scelto
    gt = val_gt if split == "val" else test_gt

    print(f"Immagini nel {split} set: {len(dataset)}")
    print(f"Grid search su metodi={METHODS}, bins={BINS_LIST}")

    results = grid_search(dataset, gt)
    # Salva i risultati in CSV per analisi successive o visualizzazione
    save_grid_search_csv(results, "output/grid_search_results.csv")
    print_summary(results)


if __name__ == "__main__":
    main()
