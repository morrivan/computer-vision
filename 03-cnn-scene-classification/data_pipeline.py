"""
data_pipeline.py

Modulo per la costruzione delle pipeline tf.data.Dataset per il training.

Gestisce:
- Download dei dataset (AID, UC Merced) tramite kagglehub.
- Preprocessing delle immagini con OpenCV (vincolo dell'assignment).
- Split stratificato train/val/test per UC Merced (70/15/15).
- Split train/val per AID (70/30).
- Creazione di tf.data.Dataset pronti per il training/validation/test.

Tutte le manipolazioni delle immagini sono fatte esclusivamente con OpenCV.
"""

# ------------------------------------------------------------------
# Import delle librerie
# ------------------------------------------------------------------
import cv2            # OpenCV: unico strumento per manipolare le immagini
import os             # Per operazioni su path
import numpy as np    # Per gestire gli array di path

from data_loader import download_aid, download_ucmerced, discover_dataset

import tensorflow as tf
from sklearn.model_selection import train_test_split

from config import IMAGE_SIZE, BATCH_SIZE, RANDOM_STATE


# ------------------------------------------------------------------
# Funzione di preprocessing per tf.data (eseguita con tf.py_function)
# ------------------------------------------------------------------
# ! OBBLIGATORIO: preprocessing delle immagini con OpenCV
# Questa funzione viene eseguita all'interno della pipeline tf.data.Dataset
# tramite tf.py_function, permettendo di usare codice Python (OpenCV) dentro TensorFlow.
def load_and_preprocess_image(image_path, label, num_classes):
    """
    Carica e preprocessa una singola immagine usando OpenCV.
    
    Poiché tf.data.Dataset lavora con tensori, i parametri sono tf.Tensor.
    Estrae i valori Python con .numpy().decode() per passarli a OpenCV.
    
    Pipeline:
    1. cv2.imread(path) -> carica in BGR
    2. cv2.cvtColor(BGR->RGB) -> conversione colore
    3. cv2.resize(IMAGE_SIZE, INTER_AREA) -> resize
    4. astype(float32) / 255.0 -> normalizzazione
    5. tf.one_hot(label, num_classes) -> label one-hot encoding
    
    Args:
        image_path: path dell'immagine (tf.Tensor di stringa)
        label: indice numerico della classe (tf.Tensor)
        num_classes: numero totale di classi (tf.Tensor)
    
    Returns:
        tuple: (immagine_preprocessata, label_one_hot)
    """
    # Estrae i valori Python dai tensori (tf.py_function richiede questo passaggio)
    image_path = image_path.numpy().decode('utf-8')
    num_classes = int(num_classes.numpy())
    
    # 1. Caricamento con OpenCV (formato BGR di default)
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Impossibile leggere l'immagine: {image_path}")
    
    # 2. Conversione BGR -> RGB (il modello è addestrato su RGB)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 3. Resize alla dimensione di input del modello (es. 128x128)
    # INTER_AREA è ottimale per il downscaling
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    
    # 4. Normalizzazione: da uint8 [0,255] a float32 [0,1]
    image = image.astype("float32")
    image /= 255.0

    # 5. One-hot encoding della label (compatibile con CategoricalCrossentropy)
    label_one_hot = tf.one_hot(label, num_classes)
    return image, label_one_hot


# ------------------------------------------------------------------
# Wrapper per integrare la funzione Python in tf.data.Dataset
# ------------------------------------------------------------------
def process_path(file_path, label, num_classes):
    """
    Wrapper per eseguire load_and_preprocess_image dentro tf.data.Dataset.
    
    tf.py_function permette di chiamare funzioni Python arbitrarie (come OpenCV)
    all'interno della pipeline TensorFlow. Restituisce i tensori con le shape
    correttamente settate.
    
    Args:
        file_path: path dell'immagine (tf.Tensor)
        label: indice della classe (tf.Tensor)
        num_classes: numero totale di classi (tf.Tensor)
    
    Returns:
        tuple: (img_tensor, label_tensor)
    """
    img, label_one_hot = tf.py_function(
        load_and_preprocess_image,
        [file_path, label, num_classes],
        [tf.float32, tf.float32]
    )
    # Imposta le shape per garantire compatibilità con il resto della pipeline
    img.set_shape([*IMAGE_SIZE, 3])      # (H, W, 3 canali)
    label_one_hot.set_shape([num_classes])  # (num_classes,)
    return img, label_one_hot


# ------------------------------------------------------------------
# Factory di tf.data.Dataset
# ------------------------------------------------------------------
def create_dataset(X_paths, y_labels, num_classes, batch_size=BATCH_SIZE, shuffle=False):
    """
    Costruisce un tf.data.Dataset da liste di path e label.
    
    La pipeline:
    1. Crea un Dataset da tensori (path, label)
    2. Applica il preprocessing (OpenCV) via map() con parallelismo
    3. Opzionale: shuffle
    4. Batch
    5. Prefetch per ottimizzare l'I/O
    
    Args:
        X_paths: lista di path delle immagini
        y_labels: lista di label numeriche
        num_classes: numero totale di classi
        batch_size: dimensione del batch
        shuffle: se True, mescola il dataset (solo per training)
    
    Returns:
        tf.data.Dataset: dataset pronto per il training/validation
    """
    # Converte le liste in array numpy (tf.data.Dataset richiede tensori)
    paths = np.array(X_paths)
    labels = np.array(y_labels)

    # Crea il dataset da coppie (path, label)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    # Applica il preprocessing in parallelo (num_parallel_calls=AUTOTUNE)
    dataset = dataset.map(
        lambda p, l: process_path(p, l, num_classes),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Shuffle solo per il training set (evita data leakage)
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(paths), reshuffle_each_iteration=True)

    # Batch e prefetch per ottimizzare le performance
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


# ------------------------------------------------------------------
# Pipeline per il dataset AID (pre-training)
# ------------------------------------------------------------------
def get_pretrain_dataset():
    """
    Crea i dataset per il pre-training su AID (Aerial Image Dataset).
    
    Split:
    - 70% training
    - 30% validation
    
    Lo split è stratificato: garantisce che tutte le classi siano presenti
    in entrambi i set nella stessa proporzione.
    
    Returns:
        tuple: (train_ds, val_ds, num_classes, class_names)
    """
    # 1. Download del dataset
    path_aid = download_aid()
    aid_root = os.path.join(path_aid, "AID")

    # 2. Esplorazione del dataset (scopre classi e immagini)
    image_paths, label_strings, class_names = discover_dataset(aid_root)

    # 3. Codifica delle label in indici numerici
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    labels_numeric = [class_to_idx[l] for l in label_strings]
    num_classes = len(class_names)

    # 4. Split stratificato 70/30
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths,
        labels_numeric,
        test_size=0.3,
        stratify=labels_numeric,
        random_state=RANDOM_STATE
    )

    # 5. Creazione dei dataset
    train_ds = create_dataset(train_paths, train_labels, num_classes, shuffle=True)
    val_ds = create_dataset(val_paths, val_labels, num_classes, shuffle=False)
    
    print(f"\nAID Dataset:")
    print(f"  Training: {len(train_paths)} immagini")
    print(f"  Validation: {len(val_paths)} immagini")
    print(f"  Classi: {num_classes}")
    
    return train_ds, val_ds, num_classes, class_names


# ------------------------------------------------------------------
# Pipeline per il dataset UC Merced (fine-tuning / full-training)
# ------------------------------------------------------------------
def get_fine_tuning_dataset():
    """
    Crea i dataset per il fine-tuning / full-training su UC Merced Land Use.
    
    Split stratificato:
    - 70% training
    - 15% validation
    - 15% test
    
    Lo split è fatto una sola volta (random_state fisso) e usato
    per tutti gli esperimenti (fine-tuning e full-training).
    
    Returns:
        tuple: (train_ds, val_ds, test_ds, num_classes, class_names)
    """
    # 1. Download del dataset
    path_ucm = download_ucmerced()
    ucm_root = os.path.join(path_ucm, "UCMerced_LandUse/Images")

    # 2. Esplorazione del dataset
    image_paths, label_strings, class_names = discover_dataset(ucm_root)

    # 3. Codifica delle label
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    labels_numeric = [class_to_idx[l] for l in label_strings]
    num_classes = len(class_names)

    # 4. Primo split: 70% train / 30% temp
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths,
        labels_numeric,
        test_size=0.3,
        stratify=labels_numeric,
        random_state=RANDOM_STATE
    )

    # 5. Secondo split: 50% del temp -> 15% val / 15% test
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.5,
        stratify=temp_labels,
        random_state=RANDOM_STATE
    )

    # 6. Creazione dei dataset
    train_ds = create_dataset(train_paths, train_labels, num_classes, shuffle=True)
    val_ds = create_dataset(val_paths, val_labels, num_classes, shuffle=False)
    test_ds = create_dataset(test_paths, test_labels, num_classes, shuffle=False)

    return train_ds, val_ds, test_ds, num_classes, class_names
