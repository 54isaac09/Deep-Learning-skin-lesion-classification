"""Métricas para clasificación en 7 clases con desbalance."""

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)

from . import datos

I_MEL = datos.CLASES.index("mel")
I_MALIGNAS = [datos.CLASES.index(c) for c in sorted(datos.MALIGNAS)]


def metricas(y_real, prob) -> dict:
    """Métricas a partir de la matriz de probabilidades (n_imágenes × 7).

    - accuracy: porcentaje de aciertos (engañosa con desbalance).
    - balanced_accuracy: promedio del recall de cada clase (métrica principal).
    - f1_macro: promedio simple del F1 de cada clase.
    - recall_melanoma: de los melanomas reales, cuántos se clasificaron como melanoma.
    - auc_melanoma: qué tan bien ordena el modelo melanoma contra el resto.
    - recall_maligna: de las lesiones malignas o precancerosas (mel, bcc, akiec),
      cuántas se clasificaron en alguna de esas tres clases.
    """
    y_real = np.asarray(y_real)
    prob = np.asarray(prob)
    pred = prob.argmax(1)
    es_maligna = np.isin(y_real, I_MALIGNAS)
    pred_maligna = np.isin(pred, I_MALIGNAS)
    return {
        "accuracy": accuracy_score(y_real, pred),
        "balanced_accuracy": balanced_accuracy_score(y_real, pred),
        "f1_macro": f1_score(y_real, pred, average="macro"),
        "recall_melanoma": recall_score(y_real == I_MEL, pred == I_MEL),
        "auc_melanoma": roc_auc_score(y_real == I_MEL, prob[:, I_MEL]),
        "recall_maligna": recall_score(es_maligna, pred_maligna),
    }


def recall_por_clase(y_real, prob) -> dict:
    pred = np.asarray(prob).argmax(1)
    r = recall_score(y_real, pred, average=None, labels=range(len(datos.CLASES)))
    return dict(zip(datos.CLASES, r))
