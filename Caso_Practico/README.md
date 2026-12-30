# 🌿 AgroVision

Clasificación de enfermedades en hojas de **tomate, papa, maíz y pimentón** con Deep Learning (transfer learning con MobileNetV2), seguimiento de experimentos con MLflow y una API REST con FastAPI.

> Herramienta de apoyo a la priorización. No reemplaza el diagnóstico de un agrónomo.

## 📊 Dataset

[New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) (Kaggle).

| | Cantidad |
|---|---|
| Dataset completo | 87.867 imágenes, 38 clases, 14 cultivos |
| Subconjunto usado | 44.079 imágenes, 19 clases, 4 cultivos |
| Hojas originales únicas | 23.731 |

### Fuga de datos detectada y corregida

En la partición original, **el 62,9 % de las imágenes de validación** (5.542 de 8.815) provenían de una hoja que también estaba en entrenamiento (copias rotadas o volteadas).

Se rehízo la partición **70/15/15 agrupando por hoja original**, sin hojas compartidas entre conjuntos:

| Train | Validación | Test |
|---|---|---|
| 30.971 | 6.578 | 6.530 |

## 🧠 Modelo

- Base: MobileNetV2 preentrenada en ImageNet
- Entrada: 224 × 224 RGB
- Aumento de datos: volteo horizontal y rotación
- Capas finales: GlobalAveragePooling, Dropout y Dense (softmax, 19 clases)
- Fine-tuning: últimas 40 capas (BatchNormalization congeladas)

## 🧪 Experimentos

| Run | Configuración | Learning rate | Dropout | F1 val | F1 test | AUC test |
|---|---|---|---|---|---|---|
| 1 | Base congelada | 1e-3 | 0,3 | 0,9196 | 0,9154 | 0,9974 |
| 2 | Base congelada | 1e-4 | 0,5 | 0,8761 | 0,8753 | 0,9942 |
| **3** | **Fine-tuning** | **1e-5** | **0,3** | **0,9531** | **0,9491** | **0,9991** |

El mejor modelo se eligió por F1 macro en validación y se registró en MLflow con el alias `staging`.

### Resultados en test (Run 3)

| Métrica | Valor |
|---|---|
| Accuracy | 0,9498 |
| Precision (macro) | 0,9506 |
| Recall (macro) | 0,9492 |
| F1-score (macro) | 0,9491 |
| ROC-AUC (OvR) | 0,9991 |

## 🚀 Cómo ejecutarlo

### Entrenamiento (Google Colab con GPU)

1. Abre `Caso_Practico/Enfermedad_Cultivo.ipynb` en Colab.
2. Activa la GPU: *Entorno de ejecución → Cambiar tipo de entorno*.
3. Crea los secretos `KAGGLE_USERNAME` y `KAGGLE_KEY`.
4. Ejecuta todas las celdas.

### API

El notebook genera estos archivos en `/content/agrovision/`. Descárgalos conservando la estructura:

```
agrovision/
├── src/api.py
└── modelos/
    ├── agrovision_best.keras
    └── clases.json
```

Desde la carpeta `agrovision/`:

```bash
pip install tensorflow fastapi uvicorn python-multipart pillow numpy
uvicorn src.api:app --port 8000
```

Documentación interactiva: `http://127.0.0.1:8000/docs`

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Estado del servicio |
| POST | `/predict` | Recibe una imagen y devuelve el diagnóstico |

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@hoja.jpg"
```

Respuesta de ejemplo:

```json
{
  "cultivo": "Tomato",
  "diagnostico": "Septoria_leaf_spot",
  "confianza": 0.9996,
  "requiere_revision_agronomo": false,
  "top3": [
    {"clase": "Tomato___Septoria_leaf_spot", "probabilidad": 0.9996},
    {"clase": "Tomato___Bacterial_spot", "probabilidad": 0.0003},
    {"clase": "Tomato___healthy", "probabilidad": 0.0}
  ],
  "aviso": "Herramienta de apoyo a la priorización. No reemplaza el diagnóstico de un agrónomo."
}
```

Si la confianza es menor a 0,60, se marca para revisión de un agrónomo.

## ⚠️ Limitaciones

- Solo reconoce las 19 clases entrenadas. Cualquier otra imagen se asignará a una de ellas, a veces con alta confianza.
- No se ha validado con fotos tomadas en campo en Colombia, así que el rendimiento real puede ser menor.

## 🛠️ Tecnologías

Python · TensorFlow / Keras · scikit-learn · MLflow · FastAPI · Uvicorn · Pandas · Matplotlib · Seaborn

## 👤 Autor

Cristian Camilo Borja Ramírez