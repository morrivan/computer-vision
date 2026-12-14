import kagglehub

from utils.classification import get_classifiers, tune_and_train, save_classifier
from utils.vocabulary import train_vocabulary_minibatch
from utils.plotting import plot_confusion_matrix
from utils.results_logger import append_result, finalize_results
from utils.best_model_manager import save_best_bundle
from config import DESCRIPTOR_TYPES, K_VALUES, MAX_FEATURES, PARAM_GRIDS, VERDE, RESET
from utils.features import get_descriptor_matrix, build_bovw_histograms

if __name__ == '__main__':
    # Download dei dataset (vengono scaricati nella cartella cache del sistema)
    path_AID_dataset = kagglehub.dataset_download("jiayuanchengala/aid-scene-classification-datasets")
    path_UCM_dataset = kagglehub.dataset_download("abdulhasibuddin/uc-merced-land-use-dataset")

    print("Path AID (dataset per la creazione del vocabolario):", path_AID_dataset)
    print("Path UC Merced (dataset per il classificatore):", path_UCM_dataset)

    # parametri per decidere il modello migliore
    best_entry = None
    best_f1 = -1.0

    # Esperimenti per ogni configurazione
    for descriptor_type in DESCRIPTOR_TYPES:
        print(f"\n{'='*70}")
        print(f"Descrittore: {descriptor_type}")
        print(f"Numero di Descrittori per immagine: {MAX_FEATURES}")
        print(f"{'='*70}")

        # Matrice dei descrittori del dataset AID (normalizzata "on the fly")
        X = get_descriptor_matrix(dataset_path=path_AID_dataset, descriptor_type=descriptor_type, max_features=MAX_FEATURES)
        print(f"Matrice descrittori pronta: {X.shape}, dtype={X.dtype}\n")

        # Apprendimento del vocabolario di visual word (minibatch kmeans)
        for K in K_VALUES:
            vocabulary = train_vocabulary_minibatch(X, K, descriptor_type=descriptor_type,
                                                    max_features=MAX_FEATURES,
                                                    cache_dir="models/vocabularies", batch_size=8192)
            print(f"Vocabolario pronto: K={K}, shape centroidi={vocabulary.cluster_centers_.shape}")

            # Costruzione istogrammi BoVW per il dataset UCM
            X_bovw, y = build_bovw_histograms(path_UCM_dataset, vocabulary, descriptor_type=descriptor_type,
                                              max_features=MAX_FEATURES, cache_dir="models/bovw")
            print(f"BoVW pronto: X={X_bovw.shape}, K={K}, immagini={len(y)}, classi={len(set(y))}")

            # Addestramento e valutazione dei classificatori con 3-fold CV
            print(f"  --- Valutazione classificatori per K={K}")
            # per ogni classificatore
            for clf_name, clf in get_classifiers().items():
                param_grid = PARAM_GRIDS[clf_name] # prendo gli iperparametri di cui voglio fare il tuning
                print(f"  {VERDE}[TUNING]{RESET} {clf_name}: griglia {param_grid}")
                model, metrics, cm, final_best_params = tune_and_train(X_bovw, y, clf, param_grid)
                print(f"  {clf_name:15s} | Acc: {metrics['accuracy']:.3f} | "
                      f"Prec: {metrics['precision']:.3f} | Rec: {metrics['recall']:.3f} | "
                      f"F1: {metrics['f1']:.3f}")
                save_classifier(model, f"{clf_name}_{descriptor_type}_tuned", K, cache_dir="models/classifiers")

                # Logging su file (result.txt) dei risultati
                append_result(descriptor_type, K, clf_name, metrics)

                # Tracciamento del miglior modello in base all'F1-score
                if metrics['f1'] > best_f1:
                    best_f1 = metrics['f1']
                    best_entry = {
                        'descriptor': descriptor_type,
                        'K': K,
                        'clf_name': clf_name,
                        'metrics': metrics,
                        'params': final_best_params
                    }

                    # Salva subito il bundle del best model (modello + vocabolario + config).
                    # Salvare ad ogni nuovo record di F1 rende il sistema più robusto
                    # contro crash o interruzioni improvvise dello script.
                    best_config = {
                        'descriptor_type': descriptor_type,
                        'K': K,
                        'max_features': MAX_FEATURES,
                        'classifier_name': clf_name,
                        'classifier_params': final_best_params,
                        'metrics': metrics,
                        'class_names': sorted(set(y))
                    }
                    save_best_bundle(model, vocabulary, best_config, output_dir="models/best")

                # Plot matrice di confusione
                class_names = sorted(set(y))
                plot_confusion_matrix(
                    cm,
                    class_names=class_names,
                    output_path=f"plots/cm_{clf_name}_K{K}_{descriptor_type}.png",
                    title=f"Confusion Matrix - {clf_name} (K={K}, {descriptor_type})"
                )
            print("")

    # Finalizza il file di riepilogo
    finalize_results(best_entry)
    print(f"\n[RISULTATI] Riepilogo salvato in: results.txt")
    if best_entry:
        print(f"[BEST] Miglior modello: {best_entry['clf_name']} | "
              f"K={best_entry['K']} | Desc={best_entry['descriptor']} | "
              f"F1={best_entry['metrics']['f1']:.4f}")
