"""
Grad-CAM: mapa de calor de las zonas de la imagen que más influyeron en la
predicción de una red convolucional.

Idea: se mide cuánto cambiaría la probabilidad de la clase predicha si cambiara
cada mapa de activación de la última capa convolucional (el gradiente). Los
mapas que más influyen se suman con más peso, y el resultado se amplía al
tamaño de la imagen.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras


def _partes(modelo):
    """Separa el modelo de fine-tuning en: red base y capas finales (cabeza)."""
    i_base = next(i for i, c in enumerate(modelo.layers) if isinstance(c, keras.Model) and c.name != "aumento")
    base = modelo.layers[i_base]
    cabeza = modelo.layers[i_base + 1:]
    return base, cabeza


def mapa_gradcam(modelo, imagen: np.ndarray, clase: int | None = None,
                 preprocesar=keras.applications.mobilenet_v2.preprocess_input):
    """Devuelve (mapa entre 0 y 1 del tamaño de la imagen, clase usada).

    `imagen` es un arreglo uint8 de tam×tam×3, como los de la caché.
    """
    base, cabeza = _partes(modelo)
    x = preprocesar(tf.convert_to_tensor(imagen[None].astype("float32")))
    with tf.GradientTape() as cinta:
        activaciones = base(x, training=False)
        cinta.watch(activaciones)
        h = activaciones
        for capa in cabeza:
            h = capa(h, training=False)
        if clase is None:
            clase = int(tf.argmax(h[0]))
        puntaje = h[:, clase]
    gradientes = cinta.gradient(puntaje, activaciones)
    pesos = tf.reduce_mean(gradientes, axis=(1, 2))                       # importancia de cada mapa
    mapa = tf.nn.relu(tf.reduce_sum(activaciones * pesos[:, None, None, :], axis=-1))[0]
    mapa = mapa / (tf.reduce_max(mapa) + 1e-8)
    mapa = tf.image.resize(mapa[..., None], imagen.shape[:2], method="bilinear")[..., 0]
    return mapa.numpy(), clase


def superponer(imagen: np.ndarray, mapa: np.ndarray, alfa: float = 0.45) -> np.ndarray:
    """Pinta el mapa de calor (colormap 'jet') sobre la imagen."""
    import matplotlib.cm as cm
    color = cm.jet(mapa)[..., :3] * 255
    return (imagen * (1 - alfa) + color * alfa).astype(np.uint8)
