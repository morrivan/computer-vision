import os
from sklearn.cluster import KMeans, MiniBatchKMeans
from config import RANDOM_STATE, CACHE_SAVE, BLU, GIALLO, RESET
import joblib

# vecchia funzione in cui si usava il kmeans. Molto onerosa in termini computazionali.
# viene sostituita da il minibatch kmeans
def train_vocabulary(X, K, descriptor_type="SIFT", max_features=200,
                     cache_dir="models/vocabularies",
                     random_state=RANDOM_STATE, n_init="auto"):
    """
    Addestra KMeans sulla matrice X per apprendere K visual words.
    Con caching su disco: se il modello esiste gia, lo carica.

    Args:
        X: numpy.ndarray (N, 128) per SIFT o (N, 32) per ORB.
        K: int, numero di cluster (dimensione vocabolario).
        descriptor_type: "SIFT" o "ORB".
        max_features: int, numero massimo di descrittori per immagine.
        cache_dir: str, dove salvare il modello.
        random_state: int, per riproducibilita.
        n_init: "auto" o int, numero di inizializzazioni KMeans.

    Returns:
        kmeans: modello KMeans addestrato (con .cluster_centers_ e .predict()).
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"kmeans_K{K}_{descriptor_type}_f{max_features}_rs{random_state}.joblib")

    # Usiamo la cache se esiste
    if os.path.exists(cache_path):
        print(f"{BLU}[CACHE]{RESET}{GIALLO}[VOCAB]{RESET} Caricato da cache: {cache_path}")
        return joblib.load(cache_path)

    # Addestramento
    print(f"{GIALLO}[VOCAB]{RESET} Addestramento KMeans con K={K} ({descriptor_type})...")
    kmeans = KMeans(n_clusters=K, n_init=n_init, random_state=random_state)
    kmeans.fit(X)

    # Salvataggio in cache
    if CACHE_SAVE:
        joblib.dump(kmeans, cache_path)
        print(f"{GIALLO}[VOCAB]{RESET} Salvato in: {cache_path}")
    else:
        print(f"{GIALLO}[VOCAB]{RESET} Salvataggio disabilitato (CACHE_SAVE=False)")
    return kmeans

# minibatch kmeans
def train_vocabulary_minibatch(X, K, descriptor_type="SIFT", max_features=200,
                                cache_dir="models/vocabularies",
                                random_state=RANDOM_STATE, batch_size=8192,
                                n_init="auto"):
    """
    Addestra MiniBatchKMeans sulla matrice X per apprendere K visual words.
    Molto piu veloce di KMeans standard su dataset grandi.
    Con caching su disco: se il modello esiste gia, lo carica.

    Args:
        X: numpy.ndarray (N, 128) per SIFT o (N, 32) per ORB.
        K: int, numero di cluster (dimensione vocabolario).
        descriptor_type: "SIFT" o "ORB".
        max_features: int, numero massimo di descrittori per immagine.
        cache_dir: str, dove salvare il modello.
        random_state: int, per riproducibilita.
        batch_size: int, dimensione del batch per ogni iterazione.
        n_init: "auto" o int, numero di inizializzazioni.

    Returns:
        mbkmeans: modello MiniBatchKMeans addestrato.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(
        cache_dir, f"mbkmeans_K{K}_{descriptor_type}_f{max_features}_rs{random_state}_bs{batch_size}.joblib"
    )

    # Usiamo la cache se esiste
    if os.path.exists(cache_path):
        print(f"{BLU}[CACHE]{RESET}{GIALLO}[VOCAB]{RESET} Caricato da cache: {cache_path}")
        return joblib.load(cache_path)

    # Addestramento
    print(f"{GIALLO}[VOCAB]{RESET} Addestramento MiniBatchKMeans con K={K} ({descriptor_type})...")
    mbkmeans = MiniBatchKMeans(
        n_clusters=K,
        batch_size=batch_size, # Numero di campioni (descrittori) processati in ogni mini-batch. Più è piccolo, più veloce per iterazione, ma meno stabile. Più è grande, più vicino a KMeans standard.
        random_state=random_state,
        n_init=n_init # Numero di volte che l'algoritmo viene eseguito con diversi centroidi iniziali. Il risultato migliore viene conservato.
    )
    mbkmeans.fit(X)

    # Salvataggio in cache
    if CACHE_SAVE:
        joblib.dump(mbkmeans, cache_path)
        print(f"{GIALLO}[VOCAB]{RESET} Salvato in: {cache_path}")
    else:
        print(f"{GIALLO}[VOCAB]{RESET} Salvataggio disabilitato (CACHE_SAVE=False)")
    return mbkmeans
