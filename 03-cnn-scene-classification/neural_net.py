"""
neural_net.py

Modulo per la definizione dell'architettura della rete convoluzionale residuale.

Contiene:
- ResidualBlock: blocco residuale custom implementato manualmente (non ResNet predefinita).
- build_residual_cnn: funzione factory che costruisce l'intera CNN per la classificazione.

Tutti i layer usano solo operazioni permesse dall'assignment (no AveragePooling,
GlobalMaxPooling2D usato per l'appiattimento come approvato dal docente).
"""

# ------------------------------------------------------------------
# Import Keras e TensorFlow
# ------------------------------------------------------------------
import keras
from keras import Model, Sequential, Layer
from keras.layers import (
    Add, BatchNormalization, Conv2D, Dense, Dropout,
    Flatten, Input, MaxPooling2D, ReLU, GlobalMaxPooling2D
)
from keras.layers import (
    RandomFlip, RandomRotation, RandomZoom,
    RandomBrightness, RandomContrast
)


# ------------------------------------------------------------------
# Decoratore Keras per la serializzazione del layer custom
# ------------------------------------------------------------------
# Il decoratore @keras.saving.register_keras_serializable() registra la classe
# nel registro interno di Keras, permettendo di salvare e caricare modelli
# che contengono questo layer senza errori di deserializzazione.
# Senza di esso, load_model() fallirebbe con "Could not locate class 'ResidualBlock'".
@keras.saving.register_keras_serializable()
class ResidualBlock(Model):
    """
    Blocco residuale custom implementato manualmente.
    
    Architettura:
    - Conv2D(3x3) -> BN -> ReLU
    - Conv2D(3x3) -> BN
    - Add(skip_connection) -> ReLU
    
    Se i canali di input e i filtri non coincidono (o stride > 1),
    viene aggiunta una proiezione 1x1 (convolution + BN) sulla shortcut.
    
    Args:
        filters: numero di filtri di output.
        stride: stride per il downsampling (default 1).
    """
    def __init__(self, filters, stride=1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.stride = stride
        self.projection = None   # shortcut adapter (Conv2D 1x1) se necessario

        # Primo ramo convoluzionale con possibile stride > 1 per downsampling
        self.conv1 = Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)
        self.bn1 = BatchNormalization()
        self.relu1 = ReLU()

        # Secondo ramo convoluzionale (sempre stride=1)
        self.conv2 = Conv2D(filters, 3, padding="same", use_bias=False)
        self.bn2 = BatchNormalization()

        self.add = Add()
        self.relu2 = ReLU()

    # ------------------------------------------------------------------
    # Metodi necessari per la serializzazione/deserializzazione in Keras 3
    # ------------------------------------------------------------------
    def get_config(self):
        """Restituisce la configurazione del layer per la serializzazione."""
        config = super().get_config()
        config.update({"filters": self.filters, "stride": self.stride})
        return config

    @classmethod
    def from_config(cls, config):
        """Ricostruisce il layer dalla configurazione salvata."""
        return cls(**config)
    
    def build(self, input_shape):
        """
        Costruisce il layer adattando la shortcut se necessario.
        
        Se il numero di canali in input != filters o se stride != 1,
        crea una proiezione 1x1 (convolution + BN) sulla shortcut
        per garantire che la somma residuale sia valida.
        """
        input_channel = input_shape[-1]
        if input_channel != self.filters or self.stride != 1:
            self.projection = Sequential([
                Conv2D(self.filters, 1, strides=self.stride, padding="same", use_bias=False),
                BatchNormalization()
            ])
        return super(ResidualBlock, self).build(input_shape)
    
    def call(self, inputs, training=False):
        """
        Forward pass del blocco residuale.
        
        Il flusso è:
        1. shortcut = inputs (o projection(shortcut) se necessario)
        2. x = conv1 -> bn1 -> relu1
        3. x = conv2 -> bn2
        4. x = x + shortcut
        5. x = relu2(x)
        """
        shortcut = inputs

        # Se c'è una proiezione, adatta la shortcut
        if self.projection is not None:
            shortcut = self.projection(shortcut, training=training)

        # Ramo convoluzionale principale
        x = self.conv1(inputs, training=training)
        x = self.bn1(x, training=training)
        x = self.relu1(x)

        x = self.conv2(x, training=training)
        x = self.bn2(x, training=training)

        # Somma residuale: l'identità preserva il gradiente
        x = self.add([x, shortcut])
        x = self.relu2(x)

        return x


# ------------------------------------------------------------------
# Funzione factory per la costruzione della rete completa
# ------------------------------------------------------------------
def build_residual_cnn(input_shape, num_classes, filters_list=None,
                       dropout_rate=0.5, mlp_units=256):
    """
    Costruisce la CNN residuale completa per la classificazione di immagini aeree.
    
    Architettura:
    1. Data Augmentation (RandomFlip, RandomRotation, RandomContrast) - solo training
    2. Blocco iniziale: Conv2D(32) -> BN -> ReLU
    3. N blocchi residuali con stride=2 per downsampling progressivo
    4. GlobalMaxPooling2D per appiattire le feature maps
    5. Classificatore MLP: Dense(mlp_units) -> BN -> ReLU -> Dropout -> Dense(num_classes)
    
    Args:
        input_shape: tupla (H, W) o (H, W, C). Se 2D, aggiunge automaticamente 3 canali.
        num_classes: numero di classi in output (30 per AID, 21 per UC Merced).
        filters_list: lista dei filtri per ogni blocco residuale (default: [32, 64, 128]).
        dropout_rate: tasso di dropout nel MLP (default: 0.5).
        mlp_units: unità del layer Dense nascosto (default: 256).
    
    Returns:
        tf.keras.Model: modello funzionale pronto per compilazione.
    """
    # Il numero di classi cambia: 30 per AID, 21 per UC Merced.
    if filters_list is None:
        filters_list = [32, 64, 128]

    # Se input_shape è 2D (es. (128, 128)), aggiunge il canale colore
    if len(input_shape) == 2:
        input_shape = (*input_shape, 3)

    # Input del modello
    inputs = Input(shape=input_shape)

    # ------------------------------------------------------------------
    # Data Augmentation (Keras layers)
    # Questi layer si attivano automaticamente solo durante il training
    # (quando training=True è passato implicitamente da model.fit).
    # ------------------------------------------------------------------
    x = RandomFlip("horizontal_and_vertical")(inputs)
    x = RandomRotation(0.25)(x)      # rotazioni più ampie
    x = RandomContrast(0.15)(x)      # cambio di contrasto

    # ------------------------------------------------------------------
    # Blocco convoluzionale iniziale prima dei blocchi residuali
    # ------------------------------------------------------------------
    x = Conv2D(32, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    # ------------------------------------------------------------------
    # Blocchi residuali: downsampling progressivo con stride=2
    # ------------------------------------------------------------------
    # Ogni blocco residuale riduce la dimensione spaziale di metà (stride=2)
    # e aumenta i filtri secondo filters_list.
    for filter in filters_list:
        x = ResidualBlock(filter, stride=2)(x)

    # ------------------------------------------------------------------
    # Appiattimento delle feature maps
    # Versione 1: GlobalMaxPooling2D (approvata dal docente)
    # Versione 2 (commentata): MaxPooling2D + Flatten
    # ------------------------------------------------------------------
    x = GlobalMaxPooling2D()(x)
    
    # ------------------------------------------------------------------
    # Classificatore MLP (Multi-Layer Perceptron)
    # Dense + BatchNorm + ReLU + Dropout
    # ------------------------------------------------------------------
    x = Dense(mlp_units)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = Dropout(dropout_rate)(x)

    # Output: logit (non probabilità! from_logits=True in training)
    outputs = Dense(num_classes)(x)
    return Model(inputs=inputs, outputs=outputs)
