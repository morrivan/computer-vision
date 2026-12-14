from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import itertools
import os
import joblib
from config import VERDE, RESET
from collections import Counter

from config import RANDOM_STATE, CACHE_SAVE

def get_classifiers():
    """Restituisce un dizionario di classificatori con iperparametri di default."""
    return {
        "SVM_RBF": SVC(kernel="rbf", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    }


# versione con solo k-fold-cross-validate (con parametri dei classificatori fissati).
# Non più usata, poichè effettuo il tuning degli iperparametri
def cross_validate_and_train(X, y, classifier, n_splits=3, random_state=RANDOM_STATE):
    """
    Esegue 3-fold cross-validation stratificata, calcola metriche medie,
    poi addestra il classificatore su tutto il dataset.

    Args:
        X: numpy.ndarray (N, K), features BoVW.
        y: list di str, etichette.
        classifier: istanza sklearn da clonare.
        n_splits: int, numero di fold.
        random_state: int.

    Returns:
        model: classificatore addestrato su tutto X, y.
        metrics: dict con le metriche medie sui fold.
        cm: numpy.ndarray, confusion matrix aggregata (somma dei fold).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    accs, precs, recs, f1s = [], [], [], []
    cms = []

    for train_idx, test_idx in skf.split(X,y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = [y[i] for i in train_idx]
        y_test = [y[i] for i in test_idx]

        # Con clone di sklearn creo un nuovo classificatore unfitted
        clf = clone(classifier)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        accs.append(accuracy_score(y_test, y_pred))
        precs.append(precision_score(y_test, y_pred, average="macro", zero_division=0.0))
        recs.append(recall_score(y_test, y_pred, average="macro", zero_division=0.0))
        f1s.append(f1_score(y_test, y_pred, average="macro", zero_division=0.0))
        cms.append(confusion_matrix(y_test, y_pred))

    metrics = {
        "accuracy": float(np.mean(accs)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "f1": float(np.mean(f1s)),
    }

    # Addestra su tutto il dataset
    model = clone(classifier)
    model.fit(X, y)

    # Confusion matrix aggregata
    cm = np.sum(cms, axis=0)

    return model, metrics, cm

# Versioni con tuning degli iperparametri e ricerca su griglia.
def tune_and_train(X, y, classifier, param_grid, n_splits=3, validation_size=0.2, random_state=RANDOM_STATE):
    """
    3-fold cross-validation con tuning degli iperparametri via validation set.
    Per ogni fold: split train/val, grid search su val set, riaddestra su train
    completo, valuta su test.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    accs, precs, recs, f1s = [], [], [], []
    cms = []
    all_best_params = []

    keys = list(param_grid.keys())
    values = list(param_grid.values())

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = [y[i] for i in train_idx]
        y_test = [y[i] for i in test_idx]

        # Split train in train_inner / val (stratificato)
        y_train_arr = np.array(y_train)
        X_train_inner, X_val, y_train_inner, y_val = train_test_split(
            X_train, y_train_arr, test_size=validation_size,
            random_state=random_state, stratify=y_train_arr
        )

        # Grid search
        best_score = -1
        best_params = None
        # prova tutte le combinazioni di iperparametri
        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            clf = clone(classifier) # clone crea un nuovo classificatore NON addestrato.
            clf.set_params(**params)
            clf.fit(X_train_inner, y_train_inner)
            score = clf.score(X_val, y_val)

            # prende nota del miglior modello e quali sono i suoi iperparametri
            if score > best_score:
                best_score = score
                best_params = params

        print(f"  Fold {fold_idx+1}: best params = {best_params}, val_acc = {best_score:.3f}")
        all_best_params.append(tuple(sorted(best_params.items())))

        # Riaddestra su train e test di k-fold con i best params
        final_clf = clone(classifier)
        final_clf.set_params(**best_params)
        final_clf.fit(X_train, y_train)
        y_pred = final_clf.predict(X_test)

        accs.append(accuracy_score(y_test, y_pred))
        precs.append(precision_score(y_test, y_pred, average="macro", zero_division=0.0))
        recs.append(recall_score(y_test, y_pred, average="macro", zero_division=0.0))
        f1s.append(f1_score(y_test, y_pred, average="macro", zero_division=0.0))
        cms.append(confusion_matrix(y_test, y_pred))

    metrics = {
        "accuracy": float(np.mean(accs)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
        "f1": float(np.mean(f1s)),
    }

    # Trova i best params più frequenti tra i fold
    counter = Counter(all_best_params)
    most_common_tuple = counter.most_common(1)[0][0]
    final_best_params = dict(most_common_tuple)
    print(f"  {VERDE}[TUNING]{RESET} Best params più frequenti: {final_best_params}")

    # Addestra modello finale su tutto il dataset (train)
    model = clone(classifier)
    model.set_params(**final_best_params)
    model.fit(X, y)

    # matrice di confusione
    cm = np.sum(cms, axis=0)
    return model, metrics, cm, final_best_params

def save_classifier(model, name, K, cache_dir="models/classifiers"):
    """Salva il classificatore con joblib"""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{name}_K{K}.joblib")
    if CACHE_SAVE:
        joblib.dump(model, path)
        print(f"  {VERDE}[CLASSIF]{RESET} Salvato: {path}")
    else:
        print(f"  {VERDE}[CLASSIF]{RESET} Salvataggio disabilitato (CACHE_SAVE=False)")
    return path
