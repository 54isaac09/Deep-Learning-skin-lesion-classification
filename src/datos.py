"""
Carga de metadatos de HAM10000, ubicación de las imágenes y división
train / val / test agrupada por lesión.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"
RUTA_DIVISION = DIR_DATOS / "division.csv"
SEMILLA = 42

# Orden fijo de las clases: el índice de cada una es su número en el modelo
CLASES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NOMBRES = {
    "akiec": "Queratosis actínica / carcinoma intraepitelial",
    "bcc": "Carcinoma basocelular",
    "bkl": "Lesión queratósica benigna",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Nevus melanocítico (lunar)",
    "vasc": "Lesión vascular",
}
NOMBRES_CORTOS = {"akiec": "Q. actínica", "bcc": "Carc. basocelular", "bkl": "Q. benigna",
                  "df": "Dermatofibroma", "mel": "Melanoma", "nv": "Nevus", "vasc": "Vascular"}
# Malignas o precancerosas: requieren atención médica
MALIGNAS = {"mel", "bcc", "akiec"}


def buscar_metadatos(dir_datos: Path = DIR_DATOS) -> Path:
    candidatos = sorted(Path(dir_datos).rglob("HAM10000_metadata*"))
    if not candidatos:
        raise FileNotFoundError(
            "No se encontró HAM10000_metadata.csv dentro de data/. "
            "Descargue el dataset (ver README) y descomprímalo en data/HAM10000/.")
    return candidatos[0]


def cargar_metadatos(dir_datos: Path = DIR_DATOS) -> pd.DataFrame:
    """Lee los metadatos y agrega la ruta de cada imagen y columnas útiles.

    Funciona con la estructura de Kaggle (HAM10000_images_part_1/2) o de
    Harvard Dataverse: busca todas las .jpg dentro de data/ y las asocia por
    nombre de archivo (image_id).
    """
    df = pd.read_csv(buscar_metadatos(dir_datos))
    rutas = {p.stem: p for p in Path(dir_datos).rglob("*.jpg")}
    df["ruta"] = df.image_id.map(rutas)
    faltan = df.ruta.isna().sum()
    if faltan:
        raise FileNotFoundError(f"Faltan {faltan} imágenes en data/.")
    df["clase"] = df.dx.map({c: i for i, c in enumerate(CLASES)})
    df["maligna"] = df.dx.isin(MALIGNAS).astype(int)
    df["age"] = df.age.fillna(df.age.median())
    return df.sort_values("image_id").reset_index(drop=True)


def crear_division(df: pd.DataFrame, semilla: int = SEMILLA) -> pd.Series:
    """Divide en train / val / test (~70/15/15) AGRUPANDO POR LESIÓN.

    Varias imágenes pueden ser de la misma lesión (misma `lesion_id`). Si una
    queda en train y otra en test, el modelo "reconoce" la lesión y las
    métricas se inflan. StratifiedGroupKFold mantiene juntas las imágenes de
    cada lesión y, a la vez, la proporción de cada clase en los tres grupos.
    """
    division = pd.Series("train", index=df.index, name="conjunto")
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=semilla)
    resto, test = next(sgkf.split(df, df.dx, groups=df.lesion_id))
    division.iloc[test] = "test"
    sub = df.iloc[resto]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=semilla)
    _, val = next(sgkf2.split(sub, sub.dx, groups=sub.lesion_id))
    division.iloc[resto[val]] = "val"
    return division


def crear_division_por_imagen(df: pd.DataFrame, semilla: int = SEMILLA) -> pd.Series:
    """División INCORRECTA (ignora la lesión). Solo para el experimento de fuga."""
    idx = np.arange(len(df))
    resto, test = train_test_split(idx, test_size=0.15, stratify=df.dx, random_state=semilla)
    tr, va = train_test_split(resto, test_size=0.15 / 0.85, stratify=df.dx.iloc[resto], random_state=semilla)
    division = pd.Series("train", index=df.index, name="conjunto")
    division.iloc[va] = "val"
    division.iloc[test] = "test"
    return division


def guardar_division(df: pd.DataFrame, division: pd.Series, ruta: Path = RUTA_DIVISION):
    pd.DataFrame({"image_id": df.image_id, "conjunto": division.values}).to_csv(ruta, index=False)


def cargar_conjuntos():
    """Devuelve el DataFrame con la columna `conjunto` según data/division.csv."""
    df = cargar_metadatos()
    div = pd.read_csv(RUTA_DIVISION).set_index("image_id").conjunto
    df["conjunto"] = df.image_id.map(div)
    if df.conjunto.isna().any():
        raise ValueError("Imágenes sin conjunto: ejecute 01_eda.ipynb")
    return df
