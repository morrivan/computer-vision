import os
from datetime import datetime

RESULTS_FILE = "results.txt"


def _ensure_header():
    """Scrive l'intestazione nel file di risultati se non esiste già."""
    if not os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "w") as f:
            f.write("=" * 90 + "\n")
            f.write("Risultati sperimentali - Bag-of-Visual-Words Classification\n")
            f.write(f"Generato il: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 90 + "\n\n")
            header = f"{'Descrittore':<12} {'K':<6} {'Classificatore':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}\n"
            f.write(header)
            f.write("-" * 90 + "\n")


def append_result(descriptor_type, K, clf_name, metrics):
    """
    Appende una riga nel file dei risultati con le metriche del modello appena valutato.

    Args:
        descriptor_type: str, tipo di descrittore (es. "SIFT").
        K: int, dimensione del vocabolario.
        clf_name: str, nome del classificatore.
        metrics: dict con chiavi 'accuracy', 'precision', 'recall', 'f1'.
    """
    _ensure_header()
    line = (
        f"{descriptor_type:<12} {K:<6} {clf_name:<20} "
        f"{metrics['accuracy']:<10.4f} {metrics['precision']:<10.4f} "
        f"{metrics['recall']:<10.4f} {metrics['f1']:<10.4f}\n"
    )
    with open(RESULTS_FILE, "a") as f:
        f.write(line)


def finalize_results(best_entry=None):
    """
    Finalizza il file dei risultati con una riga di separazione e, opzionalmente,
    l'indicazione del miglior modello trovato.

    Args:
        best_entry: dict opzionale con le chiavi 'descriptor', 'K', 'clf_name', 'metrics'.
    """
    with open(RESULTS_FILE, "a") as f:
        f.write("\n" + "=" * 90 + "\n")
        if best_entry:
            f.write(
                f"Miglior configurazione:\n"
                f"  Descrittore : {best_entry.get('descriptor')}\n"
                f"  K           : {best_entry.get('K')}\n"
                f"  Classificatore: {best_entry.get('clf_name')}\n"
                f"  F1-score    : {best_entry.get('metrics', {}).get('f1', 0):.4f}\n"
                f"  Accuracy    : {best_entry.get('metrics', {}).get('accuracy', 0):.4f}\n"
            )
        f.write("=" * 90 + "\n")
