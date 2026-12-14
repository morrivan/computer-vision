CACHE_SAVE = True  # True: salva le cache su disco; False: carica cache esistenti ma non scrive nuovi file

MAX_FEATURES = 500 # numero descrittori massimi per immagine
# K_VALUES = [50, 100, 500, 1000, 2000]
K_VALUES = [50, 100, 500, 1000] # numeri di centroidi da trovare
RANDOM_STATE = 42
DESCRIPTOR_TYPES = ["SIFT"] # verrà testato solamente SIFT, e non ORB

SIFT_PARAMS ={
    "edgeThreshold": 10.0,
    "contrastThreshold": 0.01,
}

# iperparametri per la classificazione
PARAM_GRIDS = {
    "SVM_RBF": {
        "C": [0.1, 1, 10, 100],
        # "C": [100],
        "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    },
    "RandomForest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20, 30],
    },
    "LogisticRegression": {
        "C": [0.1, 1, 10, 100],
        "solver": ["lbfgs", "saga"],
    },
}

# variabili

# estenzioni valide per le immagini
VALID_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')

# Definizione dei codici colore, da usare per la stampa
ROSSO = "\033[31m"
VERDE = "\033[32m"
GIALLO = "\033[33m"
BLU = "\033[34m"
RESET = "\033[0m"  # Fondamentale per tornare al colore di base
