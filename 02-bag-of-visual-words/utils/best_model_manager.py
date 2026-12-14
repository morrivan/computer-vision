import os
import json
import joblib

from config import GIALLO, RESET, VERDE

BEST_DIR = "models/best"


def save_best_bundle(model, vocabulary, config_dict, output_dir=BEST_DIR):
    """
    Salva il modello migliore, il vocabolario associato e un file di configurazione
    JSON in una cartella dedicata, sovrascrivendo eventuali file precedenti.

    Args:
        model: classificatore sklearn addestrato.
        vocabulary: modello KMeans/MiniBatchKMeans.
        config_dict: dict con metadati (descrittore, K, classificatore, parametri, metriche, classi).
        output_dir: str, cartella di destinazione.
    """
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, "best_model.joblib")
    vocab_path = os.path.join(output_dir, "best_vocabulary.joblib")
    config_path = os.path.join(output_dir, "best_config.json")

    joblib.dump(model, model_path)
    joblib.dump(vocabulary, vocab_path)

    # Aggiorna il config con i path effettivi per comodità in fase di caricamento
    config_dict["model_path"] = model_path
    config_dict["vocabulary_path"] = vocab_path

    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)

    print(f"  {VERDE}[BEST]{RESET} Bundle salvato in: {output_dir}")
    print(f"         Modello     -> {model_path}")
    print(f"         Vocabolario -> {vocab_path}")
    print(f"         Config      -> {config_path}")


def load_best_bundle(output_dir=BEST_DIR):
    """
    Carica il bundle del modello migliore salvato in precedenza.

    Returns:
        model, vocabulary, config_dict
    """
    config_path = os.path.join(output_dir, "best_config.json")
    model_path = os.path.join(output_dir, "best_model.joblib")
    vocab_path = os.path.join(output_dir, "best_vocabulary.joblib")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config del best model non trovato: {config_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modello best non trovato: {model_path}")
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Vocabolario best non trovato: {vocab_path}")

    with open(config_path, "r") as f:
        config = json.load(f)

    model = joblib.load(model_path)
    vocabulary = joblib.load(vocab_path)

    print(f"{GIALLO}[INFO]{RESET} Best bundle caricato da: {output_dir}")
    return model, vocabulary, config
