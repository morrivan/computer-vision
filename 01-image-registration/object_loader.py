from pathlib import Path
import cv2
import numpy as np
import csv

from _my_types import ImagePair, GroundTruth

# Estensioni di file immagine accettate dal loader
_ESTENZIONI_SUPPORTATE = {".png"}


def _ottieni_coppie_immagini(dataset_path: Path) -> list[ImagePair]:
    """
    Funzione che dato il path del dataset di val (o test), restituisce una lista di ImagePair.
    Funziona anche sulla cartella per la verifica.
    """
    coppie_immagini: list[ImagePair] = []

    # Itera sulle sottocartelle di classe (c1, c2, ...) in ordine alfabetico
    for class_dir in sorted(p for p in dataset_path.iterdir() if p.is_dir()):
        # Dizionario che raggruppa i file per nome base: { base_name: { "R": Path, "T": Path } }
        grouped_files: dict[str, dict[str, Path]] = {}

        # Scansiona i file della cartella corrente
        for file_path in sorted(class_dir.iterdir()):
            # Salta file non supportati o non regolari
            if not file_path.is_file() or file_path.suffix.lower() not in _ESTENZIONI_SUPPORTATE:
                continue

            filename = file_path.stem  # nome senza estensione
            if filename.endswith("_R"):
                # Immagine di riferimento (reference)
                base_name = filename[:-2]
                grouped_files.setdefault(base_name, {})["R"] = file_path
            elif filename.endswith("_T"):
                # Immagine da trasformare (moving)
                base_name = filename[:-2]
                grouped_files.setdefault(base_name, {})["T"] = file_path

        # Costruisce le coppie verificando che ogni base_name abbia sia _R che _T
        for base_name in sorted(grouped_files.keys()):
            files = grouped_files[base_name]
            if "R" not in files or "T" not in files:
                raise ValueError(
                    f"Pair incompleta in {class_dir.name} per '{base_name}: servono sia _R che _T."
                )

            # Carica le immagini in memoria come array BGR
            r_img = cv2.imread(str(files["R"]))
            t_img = cv2.imread(str(files["T"]))

            if r_img is None or t_img is None:
                raise ValueError(
                    f"Impossibile leggere una coppia di immagini in {class_dir.name} per '{base_name}'"
                )

            coppie_immagini.append({"name": base_name, "reference": r_img, "moving": t_img})

    return coppie_immagini


def load_dataset(split: str, dataset_path="DATASET") -> list[ImagePair]:
    """
    Carica le coppie di immagini per uno split del dataset ("val" o "test").

    Args:
        split: nome dello split da caricare (es. "val", "test" o "verifica").
        dataset_path: path alla cartella radice del dataset (assoluto o relativo allo script). Di default è la cartella "DATASET" nella stessa directory dello script.

    Returns:
        Lista di ImagePair per lo split richiesto.
    """
    base_path = Path(dataset_path)
    # Se il path è relativo, lo risolve rispetto alla directory dello script
    if not base_path.is_absolute():
        base_path = Path(__file__).resolve().parent / base_path

    split_dir = base_path / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Cartella '{split}' non trovata in: {base_path}.")

    return _ottieni_coppie_immagini(split_dir)


def load_ground_truth(
    dataset_root="DATASET",
) -> tuple[list[GroundTruth], list[GroundTruth]]:
    """
    Legge il file GT.csv e restituisce le ground truth separate per validation e test set.

    Args:
        dataset_root: path alla cartella radice del dataset contenente GT.csv.

    Returns:
        Tupla (val, test) di liste di GroundTruth.
    """
    base_path = Path(dataset_root)
    # Se il path è relativo, lo risolve rispetto alla directory dello script
    if not base_path.is_absolute():
        base_path = Path(__file__).resolve().parent / base_path

    gt_path = base_path / "GT.csv"
    if not gt_path.exists():
        raise FileNotFoundError(f"File GT non trovato: {gt_path}")

    # Liste che conterranno le ground truth per validation e test set
    val: list[GroundTruth] = []
    test: list[GroundTruth] = []

    with gt_path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            # Quattro punti di controllo sull'immagine di riferimento (coordinate x,y)
            ref_points = np.array(
                [
                    [float(row["X1_Ref"]), float(row["Y1_Ref"])],
                    [float(row["X2_Ref"]), float(row["Y2_Ref"])],
                    [float(row["X3_Ref"]), float(row["Y3_Ref"])],
                    [float(row["X4_Ref"]), float(row["Y4_Ref"])],
                ],
                dtype=np.float32,
            )

            # Corrispondenti quattro punti sull'immagine trasformata
            trans_points = np.array(
                [
                    [float(row["X1_Trans"]), float(row["Y1_Trans"])],
                    [float(row["X2_Trans"]), float(row["Y2_Trans"])],
                    [float(row["X3_Trans"]), float(row["Y3_Trans"])],
                    [float(row["X4_Trans"]), float(row["Y4_Trans"])],
                ],
                dtype=np.float32,
            )

            # oggetto GroundTruth che contiene tutte le informazioni della riga, inclusi i punti di controllo, l'angolo di rotazione e la traslazione
            entry: GroundTruth = {
                "filename": row["Filename"],
                "pair": row["Pair"],
                "dataset": row["Dataset"],
                "ref_points": ref_points,
                "trans_points": trans_points,
                "angle_deg": float(row["AngleDegree"]),  # angolo di rotazione in gradi
                "angle_rad": float(row["AngleRad"]),  # angolo di rotazione in radianti
                "tx": float(row["Tx"]),  # traslazione orizzontale
                "ty": float(row["Ty"]),  # traslazione verticale
            }

            # Smista la riga nel set corretto in base alla colonna "Dataset"
            if row["Dataset"] == "val":
                val.append(entry)
            elif row["Dataset"] == "test":
                test.append(entry)

    return val, test


def save_grid_search_csv(results: dict, output_path: str | Path) -> None:
    """Salva i risultati di grid_search in un file CSV.

    Args:
        results: dizionario restituito da grid_search,
                 con chiavi (method, bins) e valori lista di dict {"trasl", "theta"}.
        output_path: percorso del file CSV di output.
    """
    output_path = Path(output_path)
    # crea la cartella di output se non esiste
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # apriamo il file in scrittura e usa csv.writer per scrivere i dati
    with output_path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        # Intestazione del CSV
        writer.writerow(
            [
                "Method",
                "Bins",
                "Img",
                "tx_st",  # traslazione x stimata
                "ty_st",  # traslazione y stimata
                "theta_st_deg",  # angolo stimato (gradi)
                "tx_gt",  # traslazione x ground truth
                "ty_gt",  # traslazione y ground truth
                "theta_gt_deg",  # angolo ground truth (gradi)
                "MI_st",  # mutual information nel punto stimato
                "MI_gt",  # mutual information nel punto ground truth
                "Err_trasl",  # errore di traslazione
                "Err_theta_deg",  # errore angolare (gradi)
            ]
        )

        # Scrive una riga per ogni immagine e ogni combinazione (method, bins)
        for (method, bins), rows in results.items():
            for i, row in enumerate(rows):
                writer.writerow(
                    [
                        method,
                        bins,
                        i + 1,
                        f"{row['tx_st']:.6f}",
                        f"{row['ty_st']:.6f}",
                        f"{row['theta_st_deg']:.6f}",
                        f"{row['tx_gt']:.6f}",
                        f"{row['ty_gt']:.6f}",
                        f"{row['theta_gt_deg']:.6f}",
                        f"{row['mi_st']:.6f}",
                        f"{row['mi_gt']:.6f}",
                        f"{row['err_trasl']:.6f}",
                        f"{row['err_theta_deg']:.6f}",
                    ]
                )
