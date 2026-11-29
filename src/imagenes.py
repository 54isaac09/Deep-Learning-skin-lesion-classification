"""
Lectura y redimensionado de imágenes.

Leer y redimensionar 10.015 JPEG de 600×450 en cada época es lento. Por eso
se crea una sola vez una "caché": un archivo .npy con todas las imágenes ya
reducidas (por defecto 160×160 píxeles). Los notebooks la abren con
mmap_mode, que lee del disco solo lo que se necesita.
"""

from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]

# 160 px funciona en CPU. Con GPU (Colab) se puede usar 224, el tamaño
# original de entrenamiento de MobileNetV2 y DenseNet121.
TAM = 160


def leer_imagen(ruta, tam: int = TAM) -> np.ndarray:
    """Abre una imagen, la pasa a RGB y la redimensiona a tam×tam (uint8)."""
    with Image.open(ruta) as im:
        return np.asarray(im.convert("RGB").resize((tam, tam), Image.BILINEAR), dtype=np.uint8)


def ruta_cache(tam: int = TAM) -> Path:
    return RAIZ / "data" / f"cache_{tam}.npy"


def crear_cache(rutas, tam: int = TAM, forzar: bool = False) -> Path:
    """Guarda todas las imágenes redimensionadas en data/cache_<tam>.npy."""
    destino = ruta_cache(tam)
    if destino.exists() and not forzar:
        return destino
    arr = np.lib.format.open_memmap(destino, mode="w+", dtype=np.uint8, shape=(len(rutas), tam, tam, 3))
    for i, r in enumerate(rutas):
        arr[i] = leer_imagen(r, tam)
    arr.flush()
    return destino


def cargar_cache(tam: int = TAM) -> np.ndarray:
    """Abre la caché sin cargarla entera en memoria."""
    return np.load(ruta_cache(tam), mmap_mode="r")
