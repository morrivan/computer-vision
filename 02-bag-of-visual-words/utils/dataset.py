import os
import cv2

from config import VALID_IMAGE_EXTENSIONS, RESET, GIALLO

def image_generator(dataset_path, extensions=VALID_IMAGE_EXTENSIONS):
    """
    Generatore lazy che scorre ricorsivamente una cartella di immagini
    e restituisce i frame caricati con OpenCV (in formato BGR).
    Usiamo un generatore per non sovraccaricare la memoria, caricando le
    immagini mano a mano che ci servono.

    Args:
        dataset_path: str, path alla cartella radice del dataset.
        extensions: tuple, estensioni dei file da considerare.

    Yields:
        numpy.ndarray: l'immagine caricata.
        str: il path completo del file immagine (servirà come label di classe).
    """

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Path non trovato: {dataset_path}")

    # os.walk serve per percorrere ricorsivamente una directory
    # restituisce un generatore che produce una tupla di 3 elementi
    # 1. root, percorso assoluto della cartella corrente
    # 2. dirs (non usato), lista dei nomi delle sottocartelle in root
    # 3. files, lista dei nomi dei file in root
    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(extensions):
                img_path = os.path.join(root, file) # path assoluto del file
                img = cv2.imread(img_path)
                if img is not None:
                    yield img, img_path
                else:
                    print(f"{GIALLO}[WARNING]{RESET} Impossibile caricare: {img_path}")

def unlabeled_image_generator(dataset_path, extensions=VALID_IMAGE_EXTENSIONS):
    """
    Wrapper specifico per dataset senza etichette (es. AID per il vocabolario).
    Restituisce solo l'immagine, ignorando il path.
    """
    for img, _ in image_generator(dataset_path, extensions):
        yield img


# funzione che serve per mostrare l'andamento delle iterazioni
def count_images(dataset_path, extensions=VALID_IMAGE_EXTENSIONS):
    """
    Conta ricorsivamente il numero di immagini valide nel dataset
    senza caricarle in memoria.

    Args:
        dataset_path: str, path alla cartella radice del dataset.
        extensions: tuple, estensioni dei file da considerare.

    Returns:
        int: numero totale di immagini valide.
    """
    if not os.path.exists(dataset_path):
        return 0

    count = 0
    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(extensions):
                count += 1
    return count
