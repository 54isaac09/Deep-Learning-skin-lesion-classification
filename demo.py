"""
Demo: clasifica la imagen dermatoscópica de una lesión de la piel.

Uso:
    python demo.py ejemplos/mel_ISIC_0032081.jpg
    python demo.py ejemplos/*.jpg
    python demo.py imagen.jpg --gradcam mapa.png     # guarda el mapa de calor

Usa el modelo final elegido en validación: un ensamble que promedia
  1) DenseNet121 congelada + regresión logística, y
  2) MobileNetV2 con fine-tuning.
Muestra las 3 clases más probables y la probabilidad total de que la lesión
sea maligna o precancerosa (melanoma, carcinoma basocelular o queratosis
actínica). El mapa de calor (Grad-CAM) se calcula con la MobileNetV2.

IMPORTANTE: es un ejercicio académico, NO una herramienta de diagnóstico.
El modelo aprendió con imágenes de dermatoscopio; con fotos de celular sus
resultados no son confiables.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
from src import datos  # noqa: E402
from src.imagenes import TAM, leer_imagen  # noqa: E402

DIR_MOD = RAIZ / "models"


def barra(p, ancho=25):
    llenos = round(p * ancho)
    return "#" * llenos + "." * (ancho - llenos)


def main():
    parser = argparse.ArgumentParser(description="Clasificador de lesiones de piel (HAM10000)")
    parser.add_argument("imagenes", nargs="+", help="ruta(s) de imagen .jpg o .png")
    parser.add_argument("--gradcam", help="archivo donde guardar el mapa de calor (solo con una imagen)")
    args = parser.parse_args()

    import joblib
    import numpy as np
    from tensorflow import keras
    from src.modelos import crear_extractor

    print("Cargando modelos (la primera vez Keras descarga los pesos de DenseNet121) ...")
    ft = keras.models.load_model(DIR_MOD / "mobilenetv2_finetuning.keras")
    lr = joblib.load(DIR_MOD / "lr_embeddings.joblib")
    extractor = crear_extractor("DenseNet121", TAM)

    for ruta in args.imagenes:
        img = leer_imagen(ruta, TAM)
        x = img[None].astype("float32")
        p_lr = lr.predict_proba(extractor.predict(x, verbose=0))[0]
        p_ft = ft.predict(x, verbose=0)[0]
        prob = (p_lr + p_ft) / 2                      # ensamble: promedio de los dos modelos
        orden = np.argsort(prob)[::-1]
        p_maligna = sum(prob[datos.CLASES.index(c)] for c in datos.MALIGNAS)

        print(f"\nImagen: {ruta}")
        for i in orden[:3]:
            c = datos.CLASES[i]
            marca = "  <- maligna/precancerosa" if c in datos.MALIGNAS else ""
            print(f"  {datos.NOMBRES[c]:48s} [{barra(prob[i])}] {prob[i] * 100:5.1f} %{marca}")
        print(f"  Probabilidad total de maligna o precancerosa: {p_maligna * 100:.1f} %")

        if args.gradcam and len(args.imagenes) == 1:
            import matplotlib.pyplot as plt
            from src.gradcam import mapa_gradcam, superponer
            mapa, clase = mapa_gradcam(ft, img)
            fig, ax = plt.subplots(1, 2, figsize=(7, 3.6))
            ax[0].imshow(img); ax[0].set_title("Imagen"); ax[0].axis("off")
            ax[1].imshow(superponer(img, mapa)); ax[1].axis("off")
            ax[1].set_title(f"Grad-CAM (MobileNetV2): {datos.NOMBRES_CORTOS[datos.CLASES[clase]]}")
            fig.tight_layout(); fig.savefig(args.gradcam, dpi=150)
            print(f"  Mapa de calor guardado en {args.gradcam}")

    print("\nRecordatorio: es un ejercicio académico, no un diagnóstico médico.")


if __name__ == "__main__":
    main()
