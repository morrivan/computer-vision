import numpy as np
import cv2

from _my_types import GroundTruth, ImagePair, RegistrationResult, RegistrationResultGT


def warp_image(img, tx, ty, theta):
    """Applica una roto-traslazione all'immagine tramite trasformazione affine.

    Args:
        img: immagine in scala di grigi (H x W).
        tx, ty: traslazione orizzontale e verticale in pixel.
        theta: angolo di rotazione in radianti.

    Returns:
        Immagine trasformata delle stesse dimensioni dell'input.
    """
    height, width = img.shape

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Matrice affine 2×3 che combina rotazione e traslazione:
    # | cos θ  -sin θ  tx |
    # | sin θ   cos θ  ty |
    roto_trasl_matrix = np.array([[cos_t, -sin_t, tx], [sin_t, cos_t, ty]])

    # la terza riga è gestita dalla funzione warpAffine, che assume sia [0,0,1]
    return cv2.warpAffine(img, roto_trasl_matrix, (width, height))


def entropy_1d(p):
    """Calcola l'entropia di Shannon di una distribuzione di probabilità discreta.

    Args:
        p: array di probabilità (non necessariamente normalizzato; i valori <= 0 vengono ignorati).

    Returns:
        Valore scalare dell'entropia H = -Σ p·log(p).
    """
    p = p[p > 0]  # scarta valori nulli o negativi per evitare log(0)
    return -np.sum(p * np.log(p))


def hist_cong(ref, mov, bins=128):
    """Calcola l'istogramma congiunto 2D tra due immagini in scala di grigi.

    Considera solo i pixel validi (intensità > 0) in entrambe le immagini,
    escludendo le aree nere introdotte dalle trasformazioni affini.

    Args:
        ref: immagine di riferimento (H x W, uint8).
        mov: immagine moving (H x W, uint8).
        bins: numero di bin per ciascun asse dell'istogramma.

    Returns:
        Matrice (bins × bins) con i conteggi dell'istogramma congiunto.
    """
    # Maschera binaria: True solo dove entrambe le immagini hanno pixel non neri
    mask = (ref > 0) & (mov > 0)
    a = ref[mask].ravel()
    b = mov[mask].ravel()
    h, _, _ = np.histogram2d(a, b, bins=bins, range=[(0, 255), (0, 255)])
    return h


def mutual_information(ref, mov, bins=128):
    """Calcola la Mutual Information (MI) tra due immagini in scala di grigi.

    La MI misura la dipendenza statistica tra le intensità delle due immagini:
    valori più alti indicano maggiore allineamento.

    Formula: MI(M, Y) = H(X) + H(Y) - H(X, Y)

    Args:
        ref: immagine di riferimento (H x W, uint8).
        mov: immagine moving (H x W, uint8).
        bins: numero di bin per l'istogramma congiunto.

    Returns:
        Valore scalare della mutual information (>= 0).
    """
    # Fallback a 0 se la sovrapposizione valida è troppo piccola
    # (succede quando la trasformazione sposta quasi tutta l'immagine fuori dai bordi)
    if ((ref > 0) & (mov > 0)).sum() < 100:
        return 0.0

    hist2d = hist_cong(ref, mov, bins=bins)

    # Distribuzione di probabilità congiunta: normalizza l'istogramma
    p_xy = hist2d / hist2d.sum()

    # Distribuzioni marginali: somma sulle righe (ref) e sulle colonne (mov)
    p_x = p_xy.sum(axis=1)  # p(ref)
    p_y = p_xy.sum(axis=0)  # p(mov)

    # Entropie marginali e congiunta
    H_ref = entropy_1d(p_x)
    H_mov = entropy_1d(p_y)
    H_cong = entropy_1d(p_xy.ravel())

    return H_ref + H_mov - H_cong


def build_pyramid(img, levels=3):
    """Costruisce una piramide gaussiana dell'immagine.

    Args:
        img: immagine di input (H x W).
        levels: numero totale di livelli (1 = solo immagine originale).

    Returns:
        Lista di immagini [scala_piena, 1/2, 1/4, ...] di lunghezza `levels`.
    """
    pyramid = [img]
    for _ in range(levels - 1):
        # pyrDown dimezza le dimensioni applicando un filtro gaussiano prima del sottocampionamento
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid  # [scala_piena, 1/2, 1/4, ...]


def optimize_multiscale(img_ref, img_mov, bins, method, options, levels):
    """Ottimizza i parametri di allineamento (tx, ty, theta) con approccio multi-scala.

    L'idea è partire dalla scala più piccola (immagine più sfocata e ridotta) dove
    l'ottimizzazione converge più facilmente verso il minimo globale, poi raffinare
    progressivamente salendo verso la scala originale.

    Args:
        img_ref: immagine di riferimento in scala di grigi.
        img_mov: immagine moving in scala di grigi.
        bins: numero di bin per la mutual information.
        method: metodo di ottimizzazione scipy (es. "Nelder-Mead", "Powell").
        options: dizionario di opzioni per scipy.optimize.minimize.
        levels: numero di livelli della piramide gaussiana.

    Returns:
        Array numpy [tx, ty, theta] con i parametri ottimizzati alla scala originale.
    """
    from scipy import optimize

    pyr_ref = build_pyramid(img_ref, levels)
    pyr_mov = build_pyramid(img_mov, levels)

    # Punto di partenza: nessuna trasformazione
    params = np.array([0.0, 0.0, 0.0])

    # Itera dai livelli più piccoli (alta scala = bassa risoluzione) verso l'originale
    for scale, (ref_s, mov_s) in enumerate(zip(reversed(pyr_ref), reversed(pyr_mov))):
        # factor converte le traslazioni dalla scala corrente alla scala originale.
        # Con 5 livelli i valori sono: 16 → 8 → 4 → 2 → 1
        factor = 2 ** (levels - 1 - scale)

        # Scala i parametri di traslazione correnti alla risoluzione del livello attuale
        params_s = params.copy()
        params_s[0] /= factor  # tx scalato
        params_s[1] /= factor  # ty scalato
        # theta è invariante rispetto alla scala

        # Ricostruisce initial_simplex adattato alla scala corrente (solo per Nelder-Mead).
        # Gli offset di traslazione vengono ridotti proporzionalmente al factor.
        opts = {k: v for k, v in (options or {}).items() if k != "initial_simplex"}
        if "initial_simplex" in (options or {}):
            offsets = np.array([[10 / factor, 0, 0], [0, 10 / factor, 0], [0, 0, 0.1]])
            opts["initial_simplex"] = np.vstack([params_s, params_s + offsets])

        # Funzione obiettivo: minimizza il negativo della MI
        # (scipy minimizza, quindi massimizzare MI ≡ minimizzare -MI)
        def objective(params, ref_s=ref_s, mov_s=mov_s):
            return -mutual_information(ref_s, warp_image(mov_s, params[0], params[1], params[2]), bins=bins)

        result = optimize.minimize(objective, x0=params_s, method=method, options=opts if opts else None)

        # Riporta i parametri trovati alla scala originale per usarli come
        # punto di partenza del livello successivo (a risoluzione maggiore)
        params = result.x.copy()
        params[0] *= factor
        params[1] *= factor

    return params


def apply_preprocess(img):
    """Applica il preprocessing all'immagine prima dell'ottimizzazione.

    Attualmente esegue solo uno smoothing gaussiano leggero per ridurre il rumore
    ad alta frequenza che può disturbare il calcolo della mutual information.
    """
    # Blur gaussiano 3×3 con sigmaX=1: riduce rumore senza perdere struttura
    img = cv2.GaussianBlur(img, (3, 3), sigmaX=1.0)
    # img = cv2.medianBlur(img, ksize=3)
    # clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # return clahe.apply(img)
    return img


# funzione usata per la verifica di immagini non presenti nel dataset iniziale
def calcola_risultato_allineamento(
    coppia_img: ImagePair,
    method: str,
    bins: int,
    method_options: dict,
    levels: int = 5,
) -> RegistrationResult:
    """Calcola i parametri di allineamento per una coppia di immagini senza ground truth.

    Esegue preprocessing, ottimizzazione multi-scala della MI e restituisce
    i parametri stimati insieme alle immagini elaborate.

    Args:
        coppia_img: ImagePair con campi "reference" e "moving" (BGR).
        method: metodo di ottimizzazione scipy.
        bins: numero di bin per la mutual information.
        method_options: opzioni aggiuntive per scipy.optimize.minimize.
        levels: numero di livelli della piramide gaussiana.

    Returns:
        RegistrationResult con parametri stimati (tx, ty, theta), MI stimata e immagini.
    """
    # Converti in scala di grigi e applica preprocessing
    img_ref = apply_preprocess(cv2.cvtColor(coppia_img["reference"].copy(), cv2.COLOR_BGR2GRAY))
    img_mov = apply_preprocess(cv2.cvtColor(coppia_img["moving"].copy(), cv2.COLOR_BGR2GRAY))

    options = method_options if method_options else None
    tx, ty, theta = optimize_multiscale(img_ref.copy(), img_mov.copy(), bins, method, options, levels=levels)

    # Applica la trasformazione stimata al moving e calcola la MI risultante
    img_warped_st = warp_image(img_mov.copy(), tx, ty, theta)
    mi_st = mutual_information(img_ref, img_warped_st, bins=bins)

    return RegistrationResult(
        tx_st=tx,
        ty_st=ty,
        theta_st_deg=np.degrees(theta),
        mi_st=mi_st,
        img_ref=img_ref,
        img_mov=img_mov,
        img_warped_st=img_warped_st,
    )


def calcola_risultato_allineamento_con_gt(
    coppia_img: ImagePair,
    gt: GroundTruth,
    method: str,
    bins: int,
    method_options: dict,
    levels: int = 5,
) -> RegistrationResultGT:
    """Calcola i parametri di allineamento e li confronta con il ground truth.

    Riusa calcola_risultato_allineamento per preprocessing e ottimizzazione, poi
    aggiunge warp GT, MI GT ed errori di traslazione e rotazione.

    Args:
        coppia_img: ImagePair con campi "reference" e "moving" (BGR).
        gt: GroundTruth con i parametri di trasformazione reali.
        method: metodo di ottimizzazione scipy.
        bins: numero di bin per la mutual information.
        method_options: opzioni aggiuntive per scipy.optimize.minimize.
        levels: numero di livelli della piramide gaussiana.

    Returns:
        RegistrationResultGT che estende RegistrationResult con i campi GT e gli errori.
    """
    # Calcola la stima senza GT
    res = calcola_risultato_allineamento(coppia_img, method, bins, method_options, levels)

    tx_gt = gt["tx"]
    ty_gt = gt["ty"]
    theta_gt = gt["angle_rad"]

    # Applica la trasformazione GT al moving per ottenere il riferimento ideale
    img_warped_gt = warp_image(res["img_mov"].copy(), tx_gt, ty_gt, theta_gt)
    mi_gt = mutual_information(res["img_ref"], img_warped_gt, bins=bins)

    # Errore di traslazione: distanza euclidea tra stima e GT nel piano (tx, ty)
    err_trasl = np.sqrt((res["tx_st"] - tx_gt) ** 2 + (res["ty_st"] - ty_gt) ** 2)
    # Errore angolare: differenza in gradi tra angolo stimato e GT
    err_theta_deg = abs(res["theta_st_deg"] - np.degrees(theta_gt))

    return RegistrationResultGT(
        **res,
        tx_gt=tx_gt,
        ty_gt=ty_gt,
        theta_gt_deg=np.degrees(theta_gt),
        mi_gt=mi_gt,
        err_trasl=err_trasl,
        err_theta_deg=err_theta_deg,
        img_warped_gt=img_warped_gt,
    )
