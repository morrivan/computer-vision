from typing import TypedDict
import numpy as np


# dizionario che indicana il nome della coppia, l'immagine di ref e l'immagine di mov
class ImagePair(TypedDict):
    name: str  # nome dell'immagine (es. zh3_02_03, ...)
    reference: np.ndarray  # immagine di reference
    moving: np.ndarray  # immagine di moving


# classe (tipo) per i dati di ground truth, contiene i parametri reali di trasformazione e le coordinate dei punti di riferimento e trasformati
class GroundTruth(TypedDict):
    filename: str  # nome del file
    pair: str  # nome della coppia (es. c1, c2, ...)
    dataset: str  # da quale dataset proviene la coppia (val o test)
    ref_points: np.ndarray  # shape (4, 2) — angoli del rettangolo nella reference
    trans_points: np.ndarray  # shape (4, 2) — angoli trasformati nella moving
    angle_deg: float  # angolo di rotazione in gradi
    angle_rad: float  # angolo di rotazione in radianti
    tx: float  # traslazione in x
    ty: float  # tralazione in y


# classe per i risultati della registrazione senza ground truth
class RegistrationResult(TypedDict):
    # parametri stimati
    tx_st: float
    ty_st: float
    theta_st_deg: float
    # mutua informazione (calcolata tramite i parametri stimati)
    mi_st: float
    # immagini (usate per la visualizzazione)
    img_ref: np.ndarray
    img_mov: np.ndarray
    img_warped_st: np.ndarray  # immagine moving allineata alla reference usando i parametri stimati


# classe per i risultati della registrazione con ground truth, estende RegistrationResult aggiungendo i parametri gt e gli errori
class RegistrationResultGT(RegistrationResult):
    # parametri ground truth
    tx_gt: float
    ty_gt: float
    theta_gt_deg: float
    # mutua informazione (calcolata tramite i parametri gt)
    mi_gt: float
    # errori (calcolati da st e gt)
    err_trasl: float  # distanza euclidea tra (tx_st, ty_st) e (tx_gt, ty_gt)
    err_theta_deg: float  # differenza del valore assoluto tra theta_st_deg e theta_gt_deg
    # immagini (usate per la visualizzazione)
    img_warped_gt: np.ndarray  # immagine moving allineata alla reference usando i parametri gt
