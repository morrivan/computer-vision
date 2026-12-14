"""
inference.py

Script per l'inferenza su una singola immagine RGB.

Utilizza il modello selezionato per predire la classe di appartenenza
(e le top-3 predizioni con probabilità) di un'immagine aerea.

Tutte le manipolazioni delle immagini sono fatte esclusivamente con OpenCV.

Come usarlo:
    python inference.py /path/to/immagine.jpg

Il modello caricato è quello fine-tuned: models/final_model_fine_tuned.keras.
I nomi delle classi vengono letti da: models/class_names.json.
"""

# ------------------------------------------------------------------
# Import delle librerie standard
# ------------------------------------------------------------------
import argparse        # Per gestire gli argomenti da linea di comando
import json            # Per leggere i nomi delle classi dal file JSON
import os              # Per controllare l'esistenza dei file

# ------------------------------------------------------------------
# Import delle librerie per il processing delle immagini e il ML
# ------------------------------------------------------------------
import cv2             # OpenCV: unico strumento permesso per manipolare le immagini
import numpy as np     # Per operazioni numeriche (es. expand_dims)
import tensorflow as tf  # Per la softmax sui logit
from keras.models import load_model  # Per caricare il modello Keras salvato

# ------------------------------------------------------------------
# Import dai moduli del progetto
# ------------------------------------------------------------------
from config import IMAGE_SIZE          # Dimensione di input del modello (128,128)
from neural_net import ResidualBlock   # Classe custom del blocco residuale


def load_class_names(json_path="models/class_names.json"):
    """
    Carica la lista dei nomi delle classi da un file JSON.
    
    Durante il training (fine_tune.py o full_training.py), i nomi delle classi
    vengono salvati in 'models/class_names.json' in modo che l'inferenza possa
    mappare l'indice numerico predetto (es. 7) al nome leggibile (es. 'forest').
    
    Args:
        json_path: path del file JSON con i nomi delle classi.
    
    Returns:
        list: lista dei nomi delle classi (es. ['agricultural', 'airplane', ...]).
    
    Raises:
        FileNotFoundError: se il file JSON non esiste (es. mai eseguito il training).
    """
    # Verifica che il file esista prima di provare a leggerlo
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"File dei nomi delle classi non trovato: {json_path}\n"
            "Assicurati di aver addestrato il modello e salvato i nomi delle classi."
        )
    # Apre il file in lettura e carica la lista JSON
    with open(json_path, "r") as f:
        return json.load(f)


def preprocess_image(image_path):
    """
    Preprocessa un'immagine per il modello usando ESCLUSIVAMENTE OpenCV.
    
    Questa funzione replica ESATTAMENTE il preprocessing usato durante il training
    in 'data_pipeline.py' (load_and_preprocess_image), garantendo che il modello
    veda l'immagine nelle stesse condizioni in cui è stato addestrato.
    
    Pipeline di preprocessing:
    1. Carica l'immagine dal disco (formato BGR di default in OpenCV)
    2. Converte il formato da BGR a RGB
    3. Effettua il resize alla dimensione di input del modello (IMAGE_SIZE)
    4. Normalizza i pixel nel range [0, 1] (float32)
    5. Aggiunge la dimensione batch per il modello Keras
    
    Args:
        image_path: path dell'immagine da preprocessare (es. '/path/to/img.jpg').
    
    Returns:
        np.ndarray: immagine preprocessata, shape (1, H, W, 3), dtype float32.
    
    Raises:
        ValueError: se cv2.imread fallisce (immagine non trovata o corrotta).
    """
    # 1. Caricamento immagine con OpenCV (default: canali in ordine BGR)
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Impossibile caricare l'immagine: {image_path}")
    
    # 2. Conversione da BGR (OpenCV) a RGB (formato atteso dal modello)
    #    Il modello è stato addestrato su immagini RGB, quindi dobbiamo convertire.
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 3. Resize alla dimensione di input configurata in config.py (128x128)
    #    INTER_AREA è scelto per il downscaling (qualità superiore)
    img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    
    # 4. Normalizzazione: converte da uint8 [0,255] a float32 [0,1]
    #    Questa è la stessa normalizzazione usata in training.
    img = img.astype("float32") / 255.0
    
    # 5. Aggiunge la dimensione batch: da (128, 128, 3) a (1, 128, 128, 3)
    #    Keras si aspetta il primo elemento come batch size.
    img = np.expand_dims(img, axis=0)
    
    return img


def predict_top3(model, image, class_names):
    """
    Esegue la predizione sul modello e restituisce le top-3 classi con probabilità.
    
    Il modello è stato addestrato con 'from_logits=True', quindi l'output grezzo
    sono logit (valori non normalizzati). Per ottenere probabilità interpretabili
    come percentuali, applichiamo la funzione softmax.
    
    Args:
        model: modello Keras caricato (restituisce logit).
        image: immagine preprocessata, shape (1, H, W, 3).
        class_names: lista dei nomi delle classi (per mappare indice -> nome).
    
    Returns:
        tuple: (
            predicted_class: str, nome della classe con probabilità massima,
            top3: list, lista di tuple (nome_classe, probabilità_percentuale)
        )
    """
    # Predizione: il modello restituisce logit (valori non limitati)
    logits = model.predict(image, verbose=0)
    
    # Applica softmax per convertire i logit in probabilità (somma = 1.0)
    # tf.nn.softmax è numericamente stabile (evita overflow)
    probs = tf.nn.softmax(logits).numpy()[0]
    
    # Trova gli indici delle 3 probabilità più alte
    # np.argsort restituisce gli indici ordinati; [-3:] prende gli ultimi 3 (più grandi)
    # [::-1] inverte l'ordine per avere il più grande per primo
    top3_indices = np.argsort(probs)[-3:][::-1]
    
    # Costruisce la lista top-3 con nomi e probabilità in percentuale
    top3 = []
    for idx in top3_indices:
        # Fallback se l'indice fosse fuori range (teoricamente impossibile)
        class_name = class_names[idx] if idx < len(class_names) else f"classe_{idx}"
        # Converte la probabilità in percentuale (es. 0.942 -> 94.2%)
        probability = probs[idx] * 100.0
        top3.append((class_name, probability))
    
    # La classe predetta è la prima della top-3 (probabilità massima)
    predicted_class = top3[0][0]
    return predicted_class, top3


def main():
    """
    Entry point dello script.
    
    Gestisce gli argomenti da linea di comando, carica modello e classi,
    preprocessa l'immagine, esegue la predizione e stampa i risultati.
    
    Uso:
        python inference.py /path/to/immagine.jpg
    
    Esempio di output:
        Top-3 classi predette:
          1. forest             -  94.20%
          2. buildings          -   3.10%
          3. harbor             -   1.50%
        Classe predetta: forest
    """
    # ------------------------------------------------------------------
    # Configurazione degli argomenti da linea di comando
    # ------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Inferenza su una singola immagine aerea con il modello selezionato."
    )
    # Argomento posizionale obbligatorio: path dell'immagine
    parser.add_argument(
        "image_path",
        type=str,
        help="Path dell'immagine RGB da classificare."
    )
    
    # Estrae gli argomenti passati dall'utente
    args = parser.parse_args()
    
    # ------------------------------------------------------------------
    # 1. Caricamento dei nomi delle classi
    # ------------------------------------------------------------------
    # Legge il file JSON creato durante il training per sapere come
    # chiamare le 21 classi del dataset UC Merced.
    print("\n[1] Caricamento nomi delle classi...")
    class_names = "models/class_names.json"      # path del file JSON
    class_names = load_class_names(class_names)  # carica la lista
    print(f"   Classi trovate: {len(class_names)}")
    
    # ------------------------------------------------------------------
    # 2. Caricamento del modello
    # ------------------------------------------------------------------
    # Carica il modello fine-tuned selezionato come migliore durante la
    # fase di model selection (es. final_model_fine_tuned.keras).
    model_path = "models/final_model_fine_tuned.keras"
    print(f"\n[2] Caricamento modello da: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modello non trovato: {model_path}")
    
    # compile=False evita il warning di mismatch dell'ottimizzatore:
    # durante il fine-tuning il numero di layer addestrabili è cambiato,
    # quindi l'ottimizzatore salvato ha un numero diverso di variabili.
    # In inferenza l'ottimizzatore non serve, quindi lo saltiamo.
    model = load_model(
        model_path,
        custom_objects={"ResidualBlock": ResidualBlock},  # necessario per deserializzare il blocco custom
        compile=False
    )
    print("   Modello caricato con successo.")
    
    # ------------------------------------------------------------------
    # 3. Preprocessing dell'immagine (esclusivamente OpenCV)
    # ------------------------------------------------------------------
    # Applica la stessa pipeline di preprocessing usata in training
    # per garantire che il modello riceva input consistenti.
    print(f"\n[3] Preprocessing dell'immagine: {args.image_path}")
    image = preprocess_image(args.image_path)
    print(f"   Shape input: {image.shape}")
    
    # ------------------------------------------------------------------
    # 4. Predizione
    # ------------------------------------------------------------------
    # Esegue il forward pass sul modello e ottiene logit -> softmax -> top-3.
    print("\n[4] Esecuzione predizione...")
    predicted_class, top3 = predict_top3(model, image, class_names)
    
    # ------------------------------------------------------------------
    # 5. Stampa formattata dei risultati
    # ------------------------------------------------------------------
    print("\n" + "=" * 50)
    print(f"Predizione per: {args.image_path}")
    print("=" * 50)
    print("\nTop-3 classi predette:")
    for i, (cls, prob) in enumerate(top3, 1):
        # Formattazione allineata: nome classe a sinistra, probabilità a destra
        print(f"  {i}. {cls:<20s} - {prob:6.2f}%")
    print("\n" + "=" * 50)
    print(f"Classe predetta: {predicted_class}")
    print("=" * 50)


# ------------------------------------------------------------------
# Entry point: esegue main() solo se lo script è lanciato direttamente
# ------------------------------------------------------------------
if __name__ == "__main__":
    main()
