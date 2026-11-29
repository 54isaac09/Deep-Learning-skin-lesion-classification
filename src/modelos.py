"""
Arquitecturas, extracción de características y utilidades de entrenamiento.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import datos
from .evaluacion import metricas

N_CLASES = len(datos.CLASES)


# --------------------------------------------------------------------------
# Modelos preentrenados (transfer learning)
# --------------------------------------------------------------------------
BASES = {
    # nombre: (constructor, función de preprocesamiento propia de la red)
    "MobileNetV2": (keras.applications.MobileNetV2, keras.applications.mobilenet_v2.preprocess_input),
    "DenseNet121": (keras.applications.DenseNet121, keras.applications.densenet.preprocess_input),
}


def base_preentrenada(nombre: str, tam: int):
    """Red entrenada con ImageNet, sin su capa final de 1.000 clases."""
    constructor, _ = BASES[nombre]
    return constructor(include_top=False, weights="imagenet", input_shape=(tam, tam, 3))


def crear_extractor(nombre: str, tam: int):
    """Modelo que convierte una imagen (uint8 o float) en su embedding.

    El embedding es el promedio de los mapas de activación de la última capa
    convolucional: 1.280 números en MobileNetV2 y 1.024 en DenseNet121.
    Resume lo que la red "ve" en la imagen.
    """
    base = base_preentrenada(nombre, tam)
    _, preprocesar = BASES[nombre]
    entrada = keras.Input((tam, tam, 3))
    salida = layers.GlobalAveragePooling2D()(base(preprocesar(entrada), training=False))
    return keras.Model(entrada, salida, name=f"extractor_{nombre.lower()}")


def extraer_embeddings(nombre: str, X: np.ndarray, lote: int = 64) -> np.ndarray:
    """Pasa cada imagen por la red congelada y devuelve un vector por imagen."""
    extractor = crear_extractor(nombre, X.shape[1])
    # Se procesa por bloques para no convertir todas las imágenes a float32 a la vez
    bloques = [extractor.predict(np.asarray(X[i:i + 1024], dtype="float32"), batch_size=lote, verbose=0)
               for i in range(0, len(X), 1024)]
    return np.concatenate(bloques)


# --------------------------------------------------------------------------
# Aumento de datos
# --------------------------------------------------------------------------
def capa_aumento(semilla: int = datos.SEMILLA):
    """Transformaciones aleatorias que se aplican SOLO durante el entrenamiento.

    Una lesión sigue siendo la misma si se gira, se voltea o cambia un poco el
    brillo; así el modelo ve más variedad y memoriza menos.
    """
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=semilla),
        layers.RandomRotation(0.25, fill_mode="reflect", seed=semilla),
        layers.RandomZoom(0.15, fill_mode="reflect", seed=semilla),
        layers.RandomBrightness(0.1, value_range=(0, 255), seed=semilla),
        layers.RandomContrast(0.1, seed=semilla),
    ], name="aumento")


# --------------------------------------------------------------------------
# Arquitecturas
# --------------------------------------------------------------------------
def crear_cnn_propia(tam: int, tam_interno: int = 112):
    """CNN pequeña entrenada desde cero: línea base de Deep Learning.

    Reduce la imagen a 112×112 (para que entrene en CPU) y aplica cuatro
    bloques convolución + normalización + max pooling. Cada bloque duplica los
    filtros (32, 64, 128, 256) y reduce la imagen a la mitad.
    """
    entrada = keras.Input((tam, tam, 3), name="imagen")
    x = layers.Resizing(tam_interno, tam_interno)(entrada)
    x = capa_aumento()(x)
    x = layers.Rescaling(1 / 255)(x)
    for filtros in (32, 64, 128, 256):
        x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    salida = layers.Dense(N_CLASES, activation="softmax", name="probabilidades")(x)
    return keras.Model(entrada, salida, name="cnn_propia")


def crear_transfer(nombre: str, tam: int):
    """Red preentrenada + cabeza nueva de 7 clases (fine-tuning).

    Devuelve (modelo, base) para poder congelar o descongelar la base.
    """
    base = base_preentrenada(nombre, tam)
    _, preprocesar = BASES[nombre]
    entrada = keras.Input((tam, tam, 3), name="imagen")
    x = capa_aumento()(entrada)
    x = preprocesar(x)
    # training=False: las capas de normalización (BatchNorm) de la red
    # preentrenada no cambian sus estadísticas aunque se descongele la red
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    salida = layers.Dense(N_CLASES, activation="softmax", name="probabilidades")(x)
    return keras.Model(entrada, salida, name=f"ft_{nombre.lower()}"), base


# --------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------
def pesos_de_clase(y) -> dict:
    """Peso inversamente proporcional a la frecuencia de cada clase.

    Con estos pesos, equivocarse en un dermatofibroma (115 imágenes) cuesta
    mucho más que equivocarse en un nevus (6.705), y el modelo deja de
    ignorar las clases pequeñas.
    """
    conteo = np.bincount(y, minlength=N_CLASES)
    return {i: len(y) / (N_CLASES * c) for i, c in enumerate(conteo)}


class GuardarMejor(keras.callbacks.Callback):
    """Al final de cada época mide la accuracy balanceada en validación,
    guarda los pesos de la mejor época y detiene el entrenamiento si no
    mejora en `paciencia` épocas (early stopping)."""

    def __init__(self, X_val, y_val, paciencia: int = 5):
        super().__init__()
        self.X_val, self.y_val, self.paciencia = X_val, y_val, paciencia
        self.mejor, self.mejores_pesos, self.sin_mejora = -1.0, None, 0
        self.historia = []

    def on_epoch_end(self, epoca, logs=None):
        prob = self.model.predict(self.X_val, batch_size=128, verbose=0)
        bal = metricas(self.y_val, prob)["balanced_accuracy"]
        self.historia.append(bal)
        print(f"  época {epoca + 1}: accuracy balanceada val = {bal:.4f}")
        if bal > self.mejor:
            self.mejor, self.mejores_pesos, self.sin_mejora = bal, self.model.get_weights(), 0
        else:
            self.sin_mejora += 1
            if self.sin_mejora >= self.paciencia:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.mejores_pesos is not None:
            self.model.set_weights(self.mejores_pesos)
