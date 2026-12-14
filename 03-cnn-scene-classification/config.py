"""
config.py

Modulo di configurazione centralizzata per tutto il progetto.

Contiene:
- Iperparametri della rete (dimensioni, filtri, batch)
- Iperparametri di training (learning rate, epoche, pazienza)
- Path di salvataggio dei modelli
- Seed per la riproducibilità
- Costanti varie (estensioni immagini, numero di classi)

Importare questo modulo all'inizio di ogni script garantisce che i seed
siano settati prima di qualsiasi operazione casuale.
"""

# ------------------------------------------------------------------
# Configurazione dei seed per riproducibilità
# ------------------------------------------------------------------
# È fondamentale che questi seed siano settati PRIMA di importare altri
# moduli che usano randomicità (es. numpy, tensorflow, sklearn).

import random
random.seed(42)

import numpy as np
np.random.seed(42)

import tensorflow as tf
tf.random.set_seed(42)


# ------------------------------------------------------------------
# Iperparametri della rete
# ------------------------------------------------------------------
# Dimensione di input delle immagini (128x128 come richiesto dall'assignment:
# "sotto 200x200" per ridurre i tempi di addestramento)
IMAGE_SIZE = (128, 128)

# Dimensione del batch per il training
BATCH_SIZE = 32

# Lista dei filtri per ogni blocco residuale
# Ogni valore definisce il numero di canali di output del blocco
# Esempio: [32, 64, 128, 256] -> 4 blocchi residuali con downsampling
FILTER_LIST = [32, 64, 128, 256]


# ------------------------------------------------------------------
# Numero di classi per dataset
# ------------------------------------------------------------------
AID_NUM_CLASSES = 30      # AID (Aerial Image Dataset)
UCM_NUM_CLASSES = 21      # UC Merced Land Use Dataset


# ------------------------------------------------------------------
# Iperparametri di training: Pre-training su AID
# ------------------------------------------------------------------
PRETRAIN_LR = 5e-4        # Learning rate più alto per il pre-training
PRETRAIN_EPOCH = 100      # Numero massimo di epoche
PRETRAIN_PATIENCE = 10    # Pazienza per EarlyStopping

# Path dove salvare il modello pre-addestrato finale
PRETRAIN_MODEL_PATH = "models/final_model_pretrain.keras"


# ------------------------------------------------------------------
# Iperparametri di training: Fine-tuning su UC Merced
# ------------------------------------------------------------------
FINE_TUNE_LR = 1e-4       # Learning rate più basso per il fine-tuning
FINE_TUNE_EPOCHS = 150    # Numero massimo di epoche
FINE_TUNE_PATIENCE = 20   # Pazienza più alta (il fine-tuning è più lento)

# Path dove salvare il modello fine-tuned finale
FINE_TUNE_MODEL_PATH = "models/final_model_fine_tuned.keras"


# ------------------------------------------------------------------
# Iperparametri di training: Full training (from scratch) su UC Merced
# ------------------------------------------------------------------
FULL_TRAIN_LR = 1e-4      # Learning rate
FULL_TRAIN_EPOCHS = 150   # Numero massimo di epoche
FULL_TRAIN_PATIENCE = 15  # Pazienza per EarlyStopping

# Path dove salvare il modello full-trained finale
FULL_TRAIN_MODEL_PATH = "models/final_model_full_train.keras"


# ------------------------------------------------------------------
# Costanti varie
# ------------------------------------------------------------------
# Estensioni immagini valide per la scoperta automatica del dataset
VALID_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')

# Seed per gli split stratificati (train_test_split di sklearn)
RANDOM_STATE = 42
