# Clasificación de lesiones pigmentadas de la piel con Deep Learning

Proyecto semestral · IAMLDL 2027-1 · Universidad del Bío-Bío

Clasificación de imágenes dermatoscópicas en 7 tipos de lesión (dataset HAM10000) comparando una CNN propia, redes preentrenadas (MobileNetV2 y DenseNet121) usadas como extractores y con *fine-tuning*, un modelo de metadatos y un ensamble. El proyecto pone énfasis en el **desbalance de clases** y en la **fuga de datos** por lesiones con varias fotos.

> Ejercicio académico. **No es una herramienta de diagnóstico.**

## Entrega: notebook único

El proyecto se entrega en **un solo notebook**, en la raíz del repositorio:

**`PS_IAMLDL_Apellido_Nombre.ipynb`** (renombrar con el apellido paterno y nombre antes de subirlo a Seutils)

Sigue las 5 secciones de la pauta (problema y datos, exploración y limpieza, modelado y entrenamiento, evaluación y comparación, conclusiones). Con `ENTRENAR = False` carga las redes desde `models/` y se ejecuta completo en ~4 minutos en CPU (la primera vez tarda algo más porque crea la caché de imágenes y los embeddings). Con `ENTRENAR = True` reentrena las redes.

La carpeta `notebooks/` contiene los cuatro notebooks de desarrollo con el mismo trabajo dividido por etapas, y `informe/` un borrador en formato IEEE; ninguno de los dos es necesario para la entrega.

## Resultados

| Modelo (test, 1.431 imágenes) | Accuracy balanceada [IC 95 %] | Accuracy |
|---|---|---|
| Solo metadatos | 0,318 [0,26-0,38] | 0,375 |
| CNN propia (desde cero) | 0,482 [0,43-0,53] | 0,570 |
| MobileNetV2 con fine-tuning | 0,546 [0,49-0,59] | 0,731 |
| DenseNet121 congelada + regresión logística | 0,607 [0,56-0,66] | 0,681 |
| DenseNet121 congelada + metadatos | 0,645 [0,59-0,69] | 0,702 |
| **Ensamble DenseNet121 + MobileNetV2 (modelo final, elegido en validación)** | **0,607 [0,56-0,65]** | **0,748** |

El azar daría 0,14. Con un umbral ajustado, el modelo final detecta el 86,7 % de las lesiones malignas o precancerosas de test. Dividir los datos por imagen en vez de por lesión infla la accuracy balanceada hasta en 12 puntos (experimento del notebook 02).

## Dataset

**HAM10000** ("Human Against Machine with 10000 training images"): 10.015 imágenes dermatoscópicas de 7.470 lesiones, en 7 clases.

> P. Tschandl, C. Rosendahl y H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, art. 180161, 2018, doi: 10.1038/sdata.2018.161.

Uso **solo no comercial**. Las imágenes no se suben al repositorio (2,6 GB).

| Código | Clase | Imágenes |
|---|---|---|
| `nv` | Nevus melanocítico (lunar común) | 6.705 |
| `mel` | Melanoma | 1.113 |
| `bkl` | Lesión queratósica benigna | 1.099 |
| `bcc` | Carcinoma basocelular | 514 |
| `akiec` | Queratosis actínica / carcinoma intraepitelial | 327 |
| `vasc` | Lesión vascular | 142 |
| `df` | Dermatofibroma | 115 |

### Cómo descargarlo

**Opción A (manual):** descargar el zip desde Kaggle, https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000 (requiere cuenta gratuita), y descomprimirlo dentro de `data/HAM10000/`. Debe quedar así:

```
data/HAM10000/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/   (*.jpg)
└── HAM10000_images_part_2/   (*.jpg)
```

También sirve la versión oficial de Harvard Dataverse (https://doi.org/10.7910/DVN/DBW86T): el código busca todas las `.jpg` dentro de `data/` sin importar las carpetas.

**Opción B (Google Colab):**

```python
!pip install -q kagglehub
import kagglehub, os
ruta = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
os.makedirs("data", exist_ok=True)
!ln -s {ruta} data/HAM10000
```

Si `kagglehub` pide credenciales, cree un token en kaggle.com → *Settings* → *API*.

## Cómo reproducir

```bash
git clone https://github.com/54isaac09/Deep-Learning-skin-lesion-classification.git
cd Deep-Learning-skin-lesion-classification
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Ejecutar los notebooks en orden:

| Notebook | Etapa | Contenido | Tiempo en CPU |
|---|---|---|---|
| `01_eda.ipynb` | E-01, E-02 | Clases, desbalance, lesiones repetidas, metadatos, división por lesión, caché de 160×160 | ~2 min |
| `02_modelos_base.ipynb` | E-04, E-05 | Embeddings de redes preentrenadas + regresión logística, pesos de clase, experimento de fuga, metadatos | ~6 min |
| `03_cnn.ipynb` | E-04, E-05 | CNN propia y fine-tuning de MobileNetV2 | ~1,5 h (minutos con GPU) |
| `04_evaluacion_final.ipynb` | E-06 | Test, ensamble, recall por clase, matriz de confusión, umbral, Grad-CAM | ~3 min |

Los modelos entrenados ya están en `models/`: el notebook 04 y la demo funcionan sin reentrenar (pero sí necesitan las imágenes para el 04).

Con GPU (Colab: *Entorno de ejecución → Cambiar tipo → GPU*) se puede subir `TAM` en `src/imagenes.py` de 160 a 224.

## Demo

```bash
python demo.py ejemplos/mel_*.jpg
python demo.py ejemplos/*.jpg
python demo.py ejemplos/nv_*.jpg --gradcam mapa.png    # guarda el mapa de calor
```

Muestra las 3 clases más probables y la probabilidad total de lesión maligna o precancerosa. La demo no necesita el dataset.

## Estructura

```
├── README.md
├── requirements.txt
├── PS_IAMLDL_Apellido_Nombre.ipynb   # NOTEBOOK DE ENTREGA
├── demo.py                   # clasifica una imagen y muestra Grad-CAM
├── ejemplos/                 # una imagen de test por clase
├── data/
│   └── division.csv          # conjunto (train/val/test) de cada imagen
├── notebooks/                # notebooks de desarrollo 01 a 04
├── src/
│   ├── datos.py              # metadatos, clases y división por lesión
│   ├── imagenes.py           # lectura, redimensionado y caché
│   ├── modelos.py            # arquitecturas, embeddings y entrenamiento
│   ├── evaluacion.py         # métricas
│   └── gradcam.py            # mapas de calor
├── models/                   # modelos entrenados
├── reports/
│   ├── figures/
│   └── resultados/
└── informe/                  # borrador de informe IEEE (opcional)
```

## Integrantes

- Nombre Apellido
- Nombre Apellido
