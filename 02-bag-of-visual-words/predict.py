import os
import sys
import cv2
import numpy as np

# Aggiunge la root del progetto al path per importare i moduli locali
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import GIALLO, RESET, ROSSO, VALID_IMAGE_EXTENSIONS
from utils.features import extract_descriptors, normalize_descriptors, get_feature_descriptor
from utils.best_model_manager import load_best_bundle

# INFERENZA USANDO IL BEST MODEL SALVATO
INPUT_FOLDER = "data/test_images"  # cartella con le immagini da classificare

def image_to_bovw(image_path, descriptor, vocabulary):
    """
    Converte una singola immagine in un vettore BoW (istogramma normalizzato L2).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Impossibile caricare l'immagine: {image_path}")

    _, desc = extract_descriptors(img, descriptor)
    K = vocabulary.n_clusters

    if desc is not None:
        desc = normalize_descriptors(desc.astype(np.float32), norm="l2")
        word_ids = vocabulary.predict(desc)
        hist, _ = np.histogram(word_ids, bins=np.arange(K + 1))
    else:
        hist = np.zeros(K, dtype=np.float32)

    hist = hist.astype(np.float32)
    denom = np.linalg.norm(hist, ord=2)
    if denom > 0:
        hist /= denom

    return hist.reshape(1, -1)  # shape (1, K) per sklearn


def get_image_paths(folder, extensions=VALID_IMAGE_EXTENSIONS):
    """Raccoglie ricorsivamente i path delle immagini nella cartella."""
    image_paths = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(extensions):
                image_paths.append(os.path.join(root, file))
    return sorted(image_paths)


def main():
    # Verifica configurazione
    if not os.path.exists(INPUT_FOLDER):
        print(f"{ROSSO}[ERRORE]{RESET} Cartella di input non trovata: {INPUT_FOLDER}")
        sys.exit(1)

    # Carica il best model (modello, vocabolario e configurazione)
    model, vocabulary, config = load_best_bundle()
    descriptor_type = config['descriptor_type']
    max_features = config['max_features']

    print(f"{GIALLO}[INFO]{RESET} Configurazione best model: {config['classifier_name']} | "
          f"K={config['K']} | Desc={descriptor_type}")

    # descrittore con gli stessi parametri di addestramento
    descriptor = get_feature_descriptor(descriptor_type, nfeatures=max_features)

    image_paths = get_image_paths(INPUT_FOLDER)
    if not image_paths:
        print(f"{GIALLO}[WARNING]{RESET} Nessuna immagine trovata in: {INPUT_FOLDER}")
        sys.exit(0)

    print(f"{GIALLO}[INFO]{RESET} Trovate {len(image_paths)} immagini. Inizio inferenza...\n")

    for img_path in image_paths:
        try:
            bovw = image_to_bovw(img_path, descriptor, vocabulary)
            pred = model.predict(bovw)[0]
            filename = os.path.basename(img_path)
            print(f"{filename} -> {pred}")
        except Exception as e:
            print(f"{ROSSO}[ERRORE]{ROSSO} {img_path}: {e}")


if __name__ == "__main__":
    main()
