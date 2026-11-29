# Clasificación visual de estacionamientos: Enfoque clásico (OpenCV) vs. MobileNetV2

**Curso:** Procesamiento de Imágenes — 2026-2 (Tema N.º 3)  
**Integrantes:** `[Completar: Integrante 1 | Integrante 2 | Integrante 3 | Integrante 4]`  
**Tarea principal:** Clasificación binaria de **un espacio de estacionamiento previamente delimitado** (`0 = libre`, `1 = ocupado`).

---

## 1. Objetivo y pregunta de investigación

Comparar un método clásico de procesamiento de imágenes implementado con OpenCV (**referencia vacía + diferencia absoluta + umbralización + morfología**, ruta 5B) frente a una red neuronal convolucional preentrenada (**MobileNetV2** mediante *transfer learning* con base congelada) sobre las mismas particiones, etiquetas y conjunto de prueba de **PKLot**, evaluando desempeño global y por clima (`cloudy`, `sunny`, `rainy`), latencia CPU, tamaño de artefactos y explicabilidad (**Grad-CAM**).

> **Pregunta de investigación:** *¿En qué condiciones de iluminación y clima conviene una solución clásica frente a una CNN preentrenada al determinar si una plaza está ocupada?*

---

## 2. Estructura del repositorio

```text
.
├── proyecto_final.ipynb                                      # Notebook principal ejecutado (48 celdas: 25 Markdown + 23 código)
├── requirements.txt                                          # Dependencias validadas en Python 3.12
├── guia.md                                                   # Plan de implementación y contratos de datos/funciones
├── Proyecto_Final_Procesamiento_Imagenes_Estacionamientos.md # Propuesta técnica del proyecto
├── Trabajo final - Procesamiento de Imágenes 2026-2.pdf       # Enunciado oficial y rúbrica
├── data/
│   ├── manifest.csv                                          # Partición congelada por sesiones (3 500 train / 750 val / 750 test)
│   └── archive_audit.json                                    # Auditoría del archivo PKLot.tar.gz y licencia verificada
├── models/
│   ├── classical_config.json                                 # Hiperparámetros seleccionados y mapeo de referencias 5B
│   ├── references/                                           # 168 referencias libres extraídas exclusivamente de train
│   ├── mobilenetv2.keras                                     # Pesos guardados de MobileNetV2
│   └── mobilenetv2_config.json                               # Configuración y métricas de entrenamiento CNN
└── results/
    ├── environment.json                                      # Hardware, SO y versiones de librerías
    ├── run_config.json                                       # Semilla, política de recorte y hashes SHA-256
    ├── validation_trials.csv                                 # Búsqueda en cuadrícula de 5B sobre validación
    ├── history.csv                                           # Historial por época de MobileNetV2 (incluye val_f1_occupied)
    ├── predictions_test.csv                                  # Predicciones unidas por sample_id en test común
    ├── metrics.csv                                           # Métricas globales y por clima (8 filas principales)
    ├── costs.csv                                             # Latencia CPU lote 1, tamaños y costos de preparación/entrenamiento
    └── figures/                                              # Figuras fig01..fig08 de control, métricas, costos y Grad-CAM
```

> **Archivos excluidos en `.gitignore`:** el comprimido original `PKLot.tar.gz` (4.6 GB), las diapositivas de `teoria/` (196 MB), `.venv/`, `experiments/`, `data/inventory.csv`, `data/annotations.jsonl`, `data/exclusions.csv`, `data/manifest_provisional.csv` y `data/crops/`.

---

## 3. Instalación y preparación del entorno

Se recomienda usar **Python 3.12** en un entorno virtual limpio:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Para reejecutar el notebook desde cero (`MODE="train"`) o reconstruir recortes locales en `MODE="evaluate"`, colocar `PKLot.tar.gz` en la raíz del proyecto (descargable desde la [página oficial de PKLot — UFPR](https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/)). El notebook procesa `PKLot.tar.gz` por flujo secuencial (`tarfile.open(..., "r|gz")`) sin descomprimir los más de 708 000 archivos del dataset completo a disco.

---

## 4. Ejecución y reproducibilidad

La configuración del notebook se controla mediante variables de entorno (por defecto ejecuta el perfil `final` en modo `train`, reutilizando el manifiesto congelado si ya existe):

- **Prueba rápida aislada (`360` recortes en `experiments/smoke_test/`):**
  ```bash
  PKLOT_PROFILE=smoke_test PKLOT_MODE=train jupyter nbconvert --to notebook --execute proyecto_final.ipynb --output experiments/smoke_test/proyecto_final_smoke.ipynb --ExecutePreprocessor.timeout=600
  ```
- **Experimento completo (`5 000` recortes, `SEED=42`):**
  ```bash
  PKLOT_PROFILE=final PKLOT_MODE=train jupyter nbconvert --to notebook --execute proyecto_final.ipynb --output proyecto_final_verificado.ipynb --ExecutePreprocessor.timeout=1800
  ```
- **Modo solo evaluación (carga modelos y configuración congelados sin reentrenar):**
  ```bash
  PKLOT_PROFILE=final PKLOT_MODE=evaluate jupyter nbconvert --to notebook --execute proyecto_final.ipynb --output proyecto_final_verificado.ipynb --ExecutePreprocessor.timeout=600
  ```

---

## 5. Resumen de resultados experimentales (`test` común, `N = 750`)

La partición agrupa fotografías completas por `(camera_id, capture_date)` (`3 500` entrenamiento, `750` validación y `750` prueba; `250` recortes por clima con `125` libres y `125` ocupados).

| Condición | Método | Precision | Recall | F1 (ocupado) | Macro-F1 | Accuracy | N |
|---|---|---:|---:|---:|---:|---:|---:|
| Global | Clásico 5B (Ref. vacía) | 0.8554 | 0.9467 | 0.8987 | 0.8930 | 0.8933 | 750 |
| Global | CNN MobileNetV2 | 0.9920 | 0.9973 | 0.9947 | 0.9947 | 0.9947 | 750 |
| `cloudy` | Clásico 5B / MobileNetV2 | 0.8605 / 1.0000 | 0.8880 / 0.9920 | 0.8740 / 0.9960 | 0.8720 / 0.9960 | 0.8720 / 0.9960 | 250 |
| `sunny` | Clásico 5B / MobileNetV2 | 0.8108 / 0.9921 | 0.9600 / 1.0000 | 0.8791 / 0.9960 | 0.8669 / 0.9960 | 0.8680 / 0.9960 | 250 |
| `rainy` | Clásico 5B / MobileNetV2 | 0.8986 / 0.9843 | 0.9920 / 1.0000 | 0.9430 / 0.9921 | 0.9398 / 0.9920 | 0.9400 / 0.9920 | 250 |

### Latencia y recursos (CPU lote 1, `Intel(R) Core(TM) Ultra 7 155U`, `100` imágenes × `5` repeticiones)

| Método | Calibración / Entrenamiento | Latencia media | Mediana | p95 | Tamaño artefactos |
|---|---:|---:|---:|---:|---:|
| Clásico 5B (`blur=5`, `diff_thresh=45`, `tau=0.16`) | 1.041 s | 0.1684 ms | 0.1292 ms | 0.3280 ms | 0.9616 MB |
| CNN MobileNetV2 (base congelada, mejor época 18/20) | 1096.213 s | 18.3169 ms | 17.8584 ms | 20.6873 ms | 9.1877 MB |

---

## 6. Licencia y referencias

- **Dataset PKLot:** Almeida, P. R. L., Oliveira, L. S., Britto Jr., A. S., Silva Jr., E. J., & Koerich, A. L. (2015). *PKLot – A robust dataset for parking lot classification*. *Expert Systems with Applications*, 42(11), 4937–4949. Licencia verificada en `PKLot/licence` dentro del archivo original: **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Bibliotecas y modelos:** OpenCV, scikit-learn, TensorFlow/Keras (`tf.keras.applications.MobileNetV2`), pandas, NumPy, matplotlib y seaborn.
