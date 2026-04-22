# Detección de Landmarks con Redes Neuronales Convolucionales (CNN)

Este proyecto tiene como objetivo principal la detección de puntos de referencia (landmarks) en imágenes utilizando diversas aproximaciones de Deep Learning. Se han implementado y comparado dos estrategias principales:
1. **Arquitectura desde cero:** Diseño y entrenamiento de una CNN creada específicamente para este propósito.
2. **Transfer Learning:** Uso de una red pre-entrenada, ajustada para optimizar los resultados de detección.

## Instalación y Configuración

Se recomienda el uso de un entorno virtual (Conda o Python venv) para gestionar las dependencias.

### Requisitos Previos

Si dispones de una GPU NVIDIA, se recomienda encarecidamente su uso. Consulta la [guía oficial de PyTorch](https://pytorch.org/get-started/locally/) para instalar la versión específica según tu versión de CUDA.

De lo contrario, puedes instalar las librerías base mediante pip:

```bash
pip3 install torch torchvision
```

### Estructura de Datos

Para que el proyecto funcione correctamente, asegúrate de organizar el dataset de la siguiente manera dentro del directorio raíz:

```text
└─── data
     └─── landmark_images
          ├─── test
          └─── train
```
## 🛠️ Guía de Uso

Sigue estos pasos para ejecutar el proyecto correctamente utilizando los notebooks de Jupyter:

### 1. Análisis del Dataset
Si deseas realizar una revisión visual y estadística de las imágenes, clases y distribución antes de comenzar:
* Ejecuta todas las celdas de: `exploracion_dataset.ipynb`

### 2. Entrenamiento de Modelo Propio (CNN desde cero)
Para entrenar la arquitectura personalizada diseñada para este proyecto:
* Abre y ejecuta todas las celdas de: `cnn_from_scratch.ipynb`
* El progreso se guardará en `models/cnn/`.

### 3. Entrenamiento con Transfer Learning
Para utilizar una red pre-entrenada y realizar el ajuste fino:
* Abre y ejecuta todas las celdas de: `transfer_learning.ipynb`
* El progreso se guardará en la carpeta correspondiente dentro de `models/`.

### 4. Pruebas y Predicciones Finales
Para validar el funcionamiento con imágenes externas o nuevas:
1. Coloca los archivos de imagen en la carpeta `img_pruebas`.
2. Ejecuta las celdas de: `app.ipynb`

* Este notebook carga automáticamente el mejor modelo obtenido mediante **Transfer Learning** para generar las predicciones.