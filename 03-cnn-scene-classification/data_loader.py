"""
data_loader.py

Modulo per il download dei dataset e la scoperta automatica delle immagini.

Gestisce:
- Download dei dataset AID e UC Merced tramite kagglehub
- Esplorazione ricorsiva delle directory per trovare immagini e classi
- Stampa delle statistiche del dataset (numero di classi, immagini, distribuzione)

Tutte le operazioni di file system usano path standard (os.path).
"""

# ------------------------------------------------------------------
# Import delle librerie
# ------------------------------------------------------------------
import os
from collections import Counter
import kagglehub

from config import VALID_IMAGE_EXTENSIONS


# ------------------------------------------------------------------
# Download dei dataset
# ------------------------------------------------------------------
def download_aid():
    """
    Scarica il dataset AID tramite kagglehub.
    
    Il dataset AID (Aerial Image Dataset) contiene ~10.000 immagini aeree
    divise in 30 classi. Viene usato per il pre-training del modello.
    
    Returns:
        str: path locale dove il dataset è stato scaricato.
    """
    print("Download dataset AID...")
    path_aid = kagglehub.dataset_download("jiayuanchengala/aid-scene-classification-datasets")
    print(f"AID scaricato in: {path_aid}")
    return path_aid


def download_ucmerced():
    """
    Scarica il dataset UC Merced tramite kagglehub.
    
    Il dataset UC Merced Land Use contiene 2.100 immagini aeree
    divise in 21 classi. È il dataset target per il fine-tuning e
    il training from scratch.
    
    Returns:
        str: path locale dove il dataset è stato scaricato.
    """
    print("Download dataset UC Merced...")
    path_ucm = kagglehub.dataset_download("abdulhasibuddin/uc-merced-land-use-dataset")
    print(f"UC Merced scaricato in: {path_ucm}")
    return path_ucm


# ------------------------------------------------------------------
# Esplorazione del dataset
# ------------------------------------------------------------------
def discover_dataset(root_path, extensions=VALID_IMAGE_EXTENSIONS):
    """
    Esplora una directory con sottocartelle per classe e raccoglie i path delle immagini.
    
    Assunzione: ogni sottocartella di root_path è una classe diversa.
    Esempio:
        root_path/
            agricultural/
                img1.jpg
                img2.jpg
            forest/
                img3.jpg
    
    Args:
        root_path: path radice del dataset
        extensions: tuple di estensioni da considerare (default: da config.py)
    
    Returns:
        tuple: (
            image_paths: lista di path assoluti delle immagini,
            labels: lista di label stringa (nome della cartella),
            class_names: lista ordinata dei nomi delle classi uniche
        )
    """
    image_paths = []
    labels = []
    
    # os.walk esplora ricorsivamente la directory
    for root, _, files in os.walk(root_path):
        for file in files:
            # Controlla se il file ha un'estensione valida
            if file.lower().endswith(extensions):
                img_path = os.path.join(root, file)
                # La label è il nome della cartella che contiene il file
                class_name = os.path.basename(root)
                image_paths.append(img_path)
                labels.append(class_name)
    
    # Ordina per consistenza e riproducibilità (stesso ordine ad ogni run)
    combined = sorted(zip(image_paths, labels))
    image_paths = [p for p, l in combined]
    labels = [l for p, l in combined]
    
    # Trova le classi uniche ordinate alfabeticamente
    class_names = sorted(list(set(labels)))
    
    # Stampa statistiche del dataset
    print(f"Dataset in {root_path}:")
    print(f"  Classi trovate: {len(class_names)}")
    print(f"  Immagini totali: {len(image_paths)}")
    
    # Distribuzione per classe (utile per verificare lo sbilanciamento)
    class_counts = Counter(labels)
    print(f"  Distribuzione: {dict(class_counts)}")
    
    return image_paths, labels, class_names
