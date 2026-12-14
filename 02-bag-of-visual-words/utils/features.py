import os
import cv2
import numpy as np
import joblib
from sklearn.cluster._kmeans import _BaseKMeans
from sklearn.preprocessing import StandardScaler

from tqdm import tqdm
from utils.dataset import unlabeled_image_generator, image_generator, count_images
from config import BLU, GIALLO, RESET, SIFT_PARAMS, CACHE_SAVE

# funzione che restituisce l'oggetto per estrarre il descrittore con tutte le opzioni che gli abbiamo indicato
def get_feature_descriptor(algorithm_name, nfeatures, **kwargs):
    """
    Funzione per inizializzare il descrittore corretto.
    """
    if algorithm_name.upper() == "SIFT":
        edgeThreshold = SIFT_PARAMS["edgeThreshold"]
        contrastThreshold = SIFT_PARAMS["contrastThreshold"]
        return cv2.SIFT.create(nfeatures=nfeatures, edgeThreshold=edgeThreshold, contrastThreshold=contrastThreshold, **kwargs)
    elif algorithm_name.upper() == "ORB":
        return cv2.ORB.create(nfeatures=nfeatures, **kwargs)
    # non ancora implementato correttamente
    # elif algorithm_name.upper() == "FAST":
    #     return cv2.FastFeatureDetector.create(**kwargs)
    else:
        raise ValueError(f"Algoritmo {algorithm_name} non supportato.")

def extract_descriptors(image, descriptor: cv2.Feature2D):
    """
    Estrae descrittori da una singola immagine.

    Args:
        image: numpy.ndarray, immagine in formato BGR (OpenCV).
        descriptor_type: Algoritmo da utilizzare, "SIFT" o "ORB".
        max_features: int, numero massimo di descrittori da estrarre.

    Returns:
        kp: list di cv2.KeyPoint rilevati.
        desc: numpy.ndarray (M, 128) per SIFT, (M, 32) per ORB, float32.
              Oppure None se nessun keypoint trovato.
    """

    # Gestiamo il caso in cui l'immagine sia già in scala di grigi
    if len(image.shape) == 3:
        img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = image

    kp, desc = descriptor.detectAndCompute(img_gray, None)
    if desc is not None:
        desc = desc.astype(np.float32)

    return kp, desc

def get_descriptor_matrix(dataset_path, descriptor_type="SIFT", max_features=200,
                          max_descriptors=None, cache_dir="models/descriptors"):
    """
    Accumula i descrittori da tutte le immagini del dataset in
    un'unica matrice X. Con caching su disco tramite np.save.

    Il nome del file cache include i parametri e il tipo di descrittore,
    per ricalcolare automaticamente se questi cambiano.

    Args:
        dataset_path: str, path al dataset AID.
        descriptor_type: algoritmo, "SIFT" o "ORB".
        max_features: int, max descrittori per immagine.
        max_descriptors: int o None, se specificato sottocampiona a questo numero.
        cache_dir: str, directory dove salvare/caricare la matrice.

    Returns:
        X: numpy.ndarray (N, 128) per SIFT, (N, 32) per ORB, float32.
    """
    os.makedirs(cache_dir, exist_ok=True)

    # tag che verrano usati per creare il file di cache. Servono anche per riconoscere che
    # tipo di dati e parametri sono stati usati per quel determinato "file"
    feat_tag = f"{descriptor_type}_f{max_features}"
    desc_tag = f"d{max_descriptors}" if max_descriptors else "dall"
    cache_path = os.path.join(cache_dir, f"X_{feat_tag}_{desc_tag}.npy")

    # controllo dal config per vedere se salvare o meno la cache
    if os.path.exists(cache_path):
        print(f"{BLU}[CACHE]{RESET} Caricata: {cache_path}")
        return np.load(cache_path)

    print(f"{BLU}[CACHE]{RESET} Calcolo matrice da zero ({descriptor_type})...")
    # poichè non si può creare un array numpy che si incrementa in size dinamicamente:
    # si crea una lista python e poi si converte
    all_descriptors = []
    descriptor = get_feature_descriptor(descriptor_type, max_features)
    n_images = count_images(dataset_path)

    # mostra l'andamento (grafico) del processo. Libreria tqdm
    for img in tqdm(unlabeled_image_generator(dataset_path), total=n_images,
                    desc="Estrazione descrittori"):
        _, desc = extract_descriptors(img, descriptor)
        if desc is not None:
            desc = normalize_descriptors(desc.astype(np.float32), norm="l2")
            all_descriptors.append(desc)

    if not all_descriptors:
        return np.empty((0, 128 if descriptor_type == "SIFT" else 32), dtype=np.float32)

    # conversione da lista python ad array numpy
    X = np.vstack(all_descriptors)

    # eventuale campionamento
    if max_descriptors is not None and X.shape[0] > max_descriptors:
        idx = np.random.choice(X.shape[0], max_descriptors, replace=False)
        X = X[idx]

    # salva l'oggetto numpy
    if CACHE_SAVE:
        np.save(cache_path, X)
        print(f"{BLU}[CACHE]{RESET} Salvata: {cache_path} shape={X.shape}")
    else:
        print(f"{BLU}[CACHE]{RESET} Salvataggio disabilitato (CACHE_SAVE=False)")
    return X

# prima veniva usata su tutta la matrice, adesso avviene per ogni campione.
# la funzione va bene anche se stata scritta per il metodo precedente
def normalize_descriptors(X, norm="l2"):
    """
    Normalizza ogni riga (ogni descrittore) della matrice X.

    Args:
        X: numpy.ndarray (N, 128).
        norm: "l1" o "l2".

    Returns:
        X_norm: numpy.ndarray stessa shape di X.
    """

    # denom indica la norma
    if norm == "l1":
        denom = np.linalg.norm(X, ord=1, axis=1, keepdims=True)
    elif norm == "l2":
        denom = np.linalg.norm(X, ord=2, axis=1, keepdims=True)
    else:
        raise ValueError(f"Norma non supportata: {norm}. Usa 'l1' o 'l2'.")

    # per normalizzare si divide per la norma
    denom[denom == 0] = 1
    return X / denom


def build_bovw_histograms(dataset_path, vocabulary: _BaseKMeans, descriptor_type="SIFT",
                          max_features=200, cache_dir="models/bovw"):
    """
    Costruisce la matrice degli istogrammi BoVW per ogni immagine del dataset.
    Ogni immagine e rappresentata come un istogramma normalizzato (L2) di K
    visual words.

    Args:
        dataset_path: str, path al dataset (UC Merced).
        vocabulary: modello KMeans/MiniBatchKMeans addestrato.
        descriptor_type: "SIFT" o "ORB".
        max_features: int, max descrittori per immagine.
        cache_dir: str, directory per il caching.

    Returns:
        X: numpy.ndarray (N_images, K), istogrammi BoVW.
        y: list di str, etichette (nome cartella) per ogni immagine.
    """
    os.makedirs(cache_dir, exist_ok=True)
    K = vocabulary.n_clusters

    # tag per creare file unici delle bovw in base ai vari parametri
    feat_tag = f"{descriptor_type}_f{max_features}"
    cache_X = os.path.join(cache_dir, f"bovw_X_K{K}_{feat_tag}.npy")
    cache_y = os.path.join(cache_dir, f"bovw_y_K{K}_{feat_tag}.joblib")

    # cache on/off
    if os.path.exists(cache_X) and os.path.exists(cache_y):
        print(f"{BLU}[CACHE]{RESET}{GIALLO}[BOVW]{RESET} Caricato da cache: K={K}, {feat_tag}")
        return np.load(cache_X), joblib.load(cache_y)

    print(f"{GIALLO}[BOVW]{RESET} Costruzione istogrammi: K={K}, {feat_tag}...")
    all_histograms = [] # X
    labels = [] # y
    descriptor = get_feature_descriptor(descriptor_type, max_features)
    n_images = count_images(dataset_path)

    for img, img_path in tqdm(image_generator(dataset_path), total=n_images,
                              desc="Costruzione BoVW"):
        _, desc = extract_descriptors(img, descriptor)

        if desc is not None:
            desc = normalize_descriptors(desc, norm="l2")
            word_ids = vocabulary.predict(desc)
            hist, _ = np.histogram(word_ids, bins=np.arange(K+1))
        else:
            hist = np.zeros(K, dtype=np.float32)

        # Normalizzazione dell'istogramma
        hist = hist.astype(np.float32)
        denom = np.linalg.norm(hist, ord=2)
        if denom > 0:
            hist /= denom

        all_histograms.append(hist)
        labels.append(os.path.basename(os.path.dirname(img_path)))

    X = np.vstack(all_histograms)
    if CACHE_SAVE:
        np.save(cache_X, X)
        joblib.dump(labels, cache_y)
        print(f"{GIALLO}[BOVW]{RESET} Salvato: {cache_X}, shape={X.shape}")
    else:
        print(f"{GIALLO}[BOVW]{RESET} Salvataggio disabilitato (CACHE_SAVE=False)")
    return X, labels
