# Guía de implementación del notebook: clasificación de estacionamientos

## 1. Propósito y contrato para el agente de IA

Implementar `proyecto_final.ipynb` a partir de `Proyecto_Final_Procesamiento_Imagenes_Estacionamientos.md`. Esta guía es un plan de generación de código, no un informe de experimentos realizados. El notebook debe comparar una solución clásica con MobileNetV2 para clasificar **un espacio previamente delimitado**: `0 = libre`, `1 = ocupado`.

Se aplicó la skill `planning-and-task-breakdown` para ordenar tareas, dependencias y verificaciones, y el criterio Ponytail para mantener una implementación mínima. Por petición del usuario, el plan y las tareas se concentran en este archivo; no crear planes duplicados en `tasks/`.

### Instrucciones obligatorias para quien genere el código

1. Leer primero el enunciado PDF, la propuesta y esta guía, incluida la validación curricular de la sección 7. Seguir las decisiones actualizadas aquí y no atribuir al curso técnicas cuya cobertura no está demostrada. Implementar las tareas en orden y ejecutar sus comprobaciones antes de avanzar.
2. Generar un notebook válido con `nbformat`, celdas Markdown explicativas en español y celdas de código ejecutables de arriba abajo. Usar funciones pequeñas dentro del notebook; no crear una aplicación, framework ni paquetes auxiliares innecesarios.
3. Usar rutas relativas a una raíz configurable con `pathlib.Path`. No incrustar rutas personales ni asumir Google Colab.
4. Mantener etiquetas, particiones y recortes comunes para ambos métodos. No utilizar test para ajustar parámetros, escoger checkpoints o decidir técnicas.
5. Registrar supuestos, errores de datos y exclusiones; no sustituir errores por datos ficticios ni capturar excepciones silenciosamente.
6. Guardar parámetros y resultados reales. Si una etapa no pudo ejecutarse, indicarlo explícitamente; no rellenar métricas, gráficas o conclusiones con resultados simulados.
7. Conservar el comprimido y el documento fuente. No sobrescribir una partición congelada al reejecutar una celda. Si cambia la configuración de datos, crear un directorio de experimento distinto.
8. Las comprobaciones de cada tarea deben quedar como pequeñas celdas de assertions o pruebas sobre fixtures sintéticos. No se necesita infraestructura de pruebas separada.
9. Al terminar cada tarea, informar celdas modificadas, artefactos producidos, comprobaciones ejecutadas y limitaciones. Marcar las casillas solo después de verificar.

### Decisiones previas

- **Método clásico tras revisar el material:** usar por defecto la tarea 5B, referencia vacía + diferencia + umbralización + morfología. El enunciado §3.B admite explícitamente umbralización y morfología; el texto extraíble de las nueve presentaciones no acredita HOG/SVM. Mantener 5A únicamente si se acredita que fue abordada en clase o el docente la autoriza. La ausencia en estos archivos no prueba que nunca se haya enseñado. No implementar ambas rutas por defecto.
- **Modelo profundo validado:** mantener MobileNetV2; aparece expresamente en `Transfer Learning y fine-tuning.pptx`, diapositiva 36. No sustituirlo por ResNet/DenseNet solo porque tengan presentaciones dedicadas.
- **Supuesto de entrega:** un notebook autocontenido, acompañado por manifiesto, modelos y resultados. No se exige la estructura modular sugerida en la propuesta, que no es obligatoria.
- **Hardware desconocido:** comenzar con una prueba pequeña; CPU es una opción válida, aunque el entrenamiento puede tardar más. No prometer tiempos ni una exactitud mínima.
- **Muestra inicial:** objetivo de 5 000 recortes, ajustable dentro del rango sugerido de 4 000–6 000 según cobertura y recursos. La diversidad de sesiones tiene prioridad sobre una cifra exacta.
- **Fuera del mínimo:** LBP, fine-tuning, pruebas entre cámaras, perturbaciones, bootstrap y superposición en fotografías completas. Añadirlos solo después de completar lo obligatorio y si hay tiempo o una petición expresa.

## 2. Dataset comprimido: respuesta y evidencia local

**Es posible trabajar a partir de `PKLot.tar.gz` sin descomprimir todo su contenido a disco.** Para interpretar imágenes y XML sí hay que descomprimir los bytes necesarios en memoria. Para entrenar varias épocas, la estrategia de esta guía es guardar una sola vez los recortes seleccionados y reutilizarlos.

### Inspección realizada

Se recorrieron los miembros del archivo local mediante lectura secuencial, sin extraer el dataset a disco. Se leyó un XML de ejemplo; no se decodificaron todas las imágenes ni se validaron todas las anotaciones.

| Dato observado | Resultado |
|---|---:|
| Tamaño del comprimido | 4 898 276 304 bytes, aproximadamente 4,90 GB / 4,56 GiB |
| Suma de tamaños de archivos internos | 5 516 598 854 bytes, aproximadamente 5,52 GB / 5,14 GiB |
| Archivos JPG, originales y recortes combinados | 708 268 |
| Archivos XML | 12 416 |
| Otros archivos | Un PDF, `licence` y `readme.txt` |

La extracción completa ocupa más que la suma lógica indicada debido a bloques, directorios y metadatos, especialmente por la cantidad de archivos pequeños. Conservar el comprimido y extraerlo todo requiere espacio para ambas copias, más los resultados. No usar el tamaño lógico como estimación exacta del espacio físico necesario.

Ejemplos reales de miembros:

```text
PKLot/PKLot/UFPR04/Rainy/2012-12-21/2012-12-21_18_20_14.xml
PKLot/PKLot/UFPR05/Sunny/2013-03-03/2013-03-03_07_45_01.jpg
PKLot/PKLot/PUCPR/Sunny/2012-09-15/2012-09-15_06_17_00.xml
PKLot/PKLotSegmented/PUC/Rainy/2012-10-25/Occupied/2012-10-25_19_38_54#050.jpg
```

El XML examinado tiene estructura `parking/space`, atributos `id` y `occupied`, y elementos `rotatedRect` y `contour/point` con coordenadas `x`, `y`. Hay recortes preexistentes en `PKLotSegmented`, pero la propuesta solicita extracción basada en XML: **generar recortes desde originales + XML es la ruta principal**.

### Comparación de estrategias

| Estrategia | Viabilidad | Uso en este proyecto |
|---|---|---|
| Leer el `.tar.gz` durante cada época | Posible con un lector personalizado; acceso aleatorio costoso y recorridos repetidos | Evitar |
| Leer secuencialmente y guardar solo la selección | No necesita extraer todo; permite entrenar con archivos normales | **Recomendada** |
| Extraer todo una vez | Simple, pero genera cientos de miles de archivos | Opcional si se necesita explorar todo |
| Guardar toda la selección decodificada en RAM | Posible si cabe, pero consume memoria y se pierde al reiniciar | No usar como requisito |

Python permite lectura secuencial con `tarfile.open(..., "r|gz")` y lectura del contenido de un miembro con `extractfile`. Una ruta interna del TAR no es una ruta que `cv2.imread` pueda abrir directamente. Véase la [documentación de tarfile](https://docs.python.org/3/library/tarfile.html).

### Algoritmo de preparación recomendado

1. **Primera pasada:** inventariar nombres y tamaños, leer XML y construir una tabla de candidatos con etiquetas y geometría. Registrar la existencia de JPG y emparejarlos por ruta sin extensión. Ignorar `PKLotSegmented` para la ruta principal. No mantener imágenes decodificadas en memoria.
2. Validar anotaciones, definir grupos, separar sesiones y seleccionar recortes. Guardar el inventario y la selección para no recalcular decisiones.
3. **Segunda pasada:** decodificar solo JPG originales que tengan plazas seleccionadas. Obtener sus bytes con `extractfile`, convertirlos con `np.frombuffer` y decodificar con `cv2.imdecode`; recortar todas las plazas seleccionadas de esa imagen y guardarlas. El orden de miembros no debe importar: la geometría ya se obtuvo en la primera pasada.
4. Validar los recortes y congelar el manifiesto final. Las ejecuciones siguientes usan esos archivos y no recorren el comprimido si el manifiesto y los artefactos son compatibles.

Aunque se guarden pocos archivos, cada pasada puede tener que recorrer gran parte o todo el flujo gzip. No prometer extracción aleatoria rápida usando offsets del TAR comprimido.

**Alternativa de reutilización:** si se decide usar `PKLotSegmented`, documentar la desviación respecto a la extracción propuesta y verificar cada recorte seleccionado contra su XML. Normalizar `PUC` a `PUCPR`, interpretar `#050` como `space_id = "50"` y contrastar `Occupied/Empty` con `occupied`. No confiar solo en los directorios ni mezclar recortes propios y oficiales sin justificar la geometría.

## 3. Estructura mínima de entrega

```text
./
├── Proyecto_Final_Procesamiento_Imagenes_Estacionamientos.md
├── guia.md
├── PKLot.tar.gz
├── proyecto_final.ipynb
├── requirements.txt
├── data/
│   ├── inventory.csv
│   ├── annotations.jsonl
│   ├── manifest.csv
│   ├── exclusions.csv
│   └── crops/
├── models/
│   ├── references/                 # referencias vacías, ruta principal
│   ├── classical_config.json
│   └── mobilenetv2.keras
└── results/
    ├── run_config.json
    ├── environment.json
    ├── validation_trials.csv
    ├── history.csv
    ├── predictions_test.csv
    ├── metrics.csv
    ├── costs.csv
    └── figures/
```

Guardar referencias en `models/references/` y su vínculo a train, preprocesamiento y umbrales en `classical_config.json`. Si se autoriza 5A, sustituir las referencias por `classical.joblib`. No crear artefactos vacíos para aparentar que una etapa terminó.

Dependencias previstas: NumPy, pandas, OpenCV, scikit-learn, TensorFlow/Keras, matplotlib, joblib y Jupyter; `nbformat`/`nbconvert` para generar y verificar el notebook. Usar biblioteca estándar para TAR, XML, JSON, hashing y tiempos. Seaborn es opcional. No instalar simultáneamente variantes incompatibles de OpenCV ni fijar versiones no probadas: registrar en `requirements.txt` las versiones compatibles del entorno efectivamente validado.

## 4. Contratos de datos y funciones

### Manifiesto final: una fila por recorte

| Columna | Contrato |
|---|---|
| `sample_id` | Único: cámara + fecha/hora + ID de plaza |
| `image_id` | Cámara + fecha/hora de la fotografía; no usar solo el timestamp |
| `crop_path` | Ruta relativa a la raíz del proyecto, con archivo existente |
| `label` | Entero 0 o 1; procede de `occupied` |
| `weather` | `sunny`, `cloudy` o `rainy` |
| `camera_id` | Identificador normalizado; conservar mapeo de nombres de origen |
| `capture_date` | Fecha ISO `YYYY-MM-DD` |
| `capture_time` | Hora de captura para auditoría temporal |
| `space_id` | Cadena normalizada; única solo dentro de su cámara |
| `group_id` | Cámara + fecha, sin incluir clima |
| `split` | `train`, `val` o `test` |
| `source_image`, `source_xml` | Nombres exactos de miembros del TAR |
| `crop_sha256` | Hash del archivo generado para detectar duplicados exactos |

Guardar el polígono y el vínculo `sample_id` en `annotations.jsonl`. Guardar configuración de recorte, semilla, selección y partición en `run_config.json`, y una huella del comprimido y del manifiesto. Calcular el SHA-256 del archivo fuente una vez, no por imagen.

### Funciones mínimas esperadas

Estas firmas son contratos orientativos, no una exigencia de crear clases o módulos:

| Función | Entrada → salida / responsabilidad |
|---|---|
| `scan_archive(archive_path)` | TAR → inventario y anotaciones validadas |
| `make_manifest(candidates, config)` | Candidatos → selección y splits reproducibles |
| `crop_space(image_bgr, polygon)` | Original y polígono → recorte BGR válido |
| `materialize_crops(archive_path, manifest, annotations)` | Segunda pasada → archivos y manifiesto verificado |
| `read_rgb(crop_path)` | Archivo → matriz RGB `uint8`, tres canales |
| `predict_reference(image_rgb, reference_rgb, valid_mask, config)` | Recorte y referencia → proporción de cambio y etiqueta; ruta principal |
| `extract_features(image_rgb, config)` | Solo 5A autorizada: recorte → vector `float32` de dimensión fija |
| `make_dataset(rows, training, config)` | Filas ordenadas → lotes CNN, shuffle solo en entrenamiento |
| `build_mobilenet(config)` | Configuración → modelo binario |
| `evaluate_predictions(y_true, y_pred)` | Etiquetas → métricas y matriz 2×2 |
| `gradcam(model, image_rgb, target_class)` | Imagen → mapa finito para clase 0 o 1 |

Toda predicción debe conservar su `sample_id`. Unir salidas por ese identificador; nunca asumir que dos loaders devuelven el mismo orden.

## 5. Plan de implementación por tareas

Cada tarea afecta celdas de `proyecto_final.ipynb` y los artefactos indicados. El alcance se limita a una etapa verificable; no implementar las siguientes antes de cerrar sus dependencias.

### Tarea 1 — Configuración y esqueleto ejecutable

**Dependencias:** ninguna. **Artefactos:** notebook, requirements y configuración de ejecución.

Generar título, integrantes como campos por completar, objetivos, alcance, clases, fuente del dataset y secciones de la propuesta. Centralizar `PROJECT_ROOT`, `ARCHIVE_PATH`, `SEED = 42`, tamaño de muestra, método clásico, modo `train`/`evaluate`, batch y épocas. Separar el modo de prueba rápida del experimento final mediante directorios diferentes.

Registrar versiones, sistema operativo, CPU, RAM y GPU disponible. Configurar semillas de Python, NumPy y TensorFlow; documentar límites de determinismo. Comprobar espacio libre antes de materializar datos. La instalación debe ser una instrucción explícita, no un efecto oculto al ejecutar evaluación.

**Aceptación y verificación:**

- [ ] Notebook válido para `nbformat.validate`, con celdas ordenadas y sin rutas personales.
- [ ] El modo y las rutas se muestran; un archivo de entrada inexistente causa un mensaje accionable.
- [ ] El entorno puede importar las dependencias elegidas y guarda sus versiones reales.

### Tarea 2 — Inventario, XML y auditoría

**Dependencias:** 1. **Artefactos:** inventory, annotations y exclusions.

Implementar la primera pasada de la sección 2. Parsear XML con `xml.etree.ElementTree`; aceptar únicamente `occupied` igual a `0` o `1`. No convertir valores ausentes en libre. Comprobar IDs repetidos, coordenadas numéricas, al menos tres puntos distintos, área no nula y pares JPG/XML existentes. Normalizar clima y nombres de cámaras explícitamente.

No extraer ciegamente con `extractall`: procesar solo miembros regulares y generar las rutas de salida propias bajo `data/`. Rechazar rutas absolutas, componentes `..` y enlaces si se permite extracción de miembros. Registrar XML malformados, pares faltantes y anotaciones excluidas con motivo.

**Aceptación y verificación:**

- [ ] Fixtures XML cubren ocupado, libre, etiqueta ausente y polígono inválido; los dos últimos se rechazan.
- [ ] Se muestra distribución por cámara, fecha, clima y clase, sin asumir que los conteos bibliográficos coinciden con el archivo local.
- [ ] Un ejemplo real queda vinculado de forma verificable a JPG, XML y plaza; no se empareja por posición en el TAR.

### Tarea 3 — Selección y partición por sesiones

**Dependencias:** 2. **Artefactos:** manifiesto provisional y configuración de selección.

Agrupar por `(camera_id, capture_date)`; un mismo día de una cámara sigue siendo un grupo aunque cambie el clima. Proponer 70/15/15 para train/val/test usando grupos enteros. Usar una búsqueda reproducible y acotada de particiones por grupos, por ejemplo `GroupShuffleSplit` primero para test y luego para val, con un máximo predefinido de candidatos. Evaluar solo cobertura y tamaños, nunca desempeño de modelos, para escoger la partición.

Buscar las dos clases y los tres climas en cada split, especialmente test. Si no hay suficientes grupos independientes, reportar la imposibilidad y adaptar muestra o proporciones; no dividir una sesión para forzar porcentajes. Seleccionar los aproximadamente 5 000 recortes después de asignar grupos, repartirlos entre sesiones y evitar que una fotografía domine la selección. Registrar si se balancearon clases: un test balanceado representa esa muestra, no la prevalencia real del estacionamiento.

Auditar timestamps y capturas cercanas entre grupos de la misma cámara; si se necesita separación temporal adicional, fijarla por escrito antes del entrenamiento. Detectar duplicados exactos al materializar y revisar una muestra de posibles casi duplicados; la agrupación reduce la fuga temporal, pero no demuestra independencia total.

**Aceptación y verificación:**

- [ ] Cada grupo e `image_id` pertenece a un solo split; las intersecciones de grupos son vacías.
- [ ] Tabla `split × weather × label` con conteos y cobertura; porcentajes reales documentados.
- [ ] Con la misma semilla, inventario y configuración se obtiene la misma selección ordenada.

### Tarea 4 — Recortes persistentes y primer flujo de datos

**Dependencias:** 3. **Artefactos:** crops, manifiesto final y figura de control.

Implementar la segunda pasada. Para minimizar complejidad, usar la caja delimitadora del contorno y una máscara poligonal común: rellenar el exterior con cero y conservar el interior. Mantener resolución del recorte antes del redimensionado particular de cada modelo. Explicar que el fondo negro es un artefacto común a ambos métodos.

Comprobar límites contra el tamaño real de la imagen; no aceptar recortes vacíos. Excluir y registrar geometrías fuera de imagen, salvo que se documente una política explícita de clipping. Comprobar `imdecode` y el resultado de escritura. Guardar los recortes como PNG y generar hashes. No cambiar el manifiesto congelado silenciosamente si falla una imagen: resolver exclusiones y volver a validar cobertura antes de congelarlo.

Mostrar originales con polígonos y recortes de diferentes cámaras/climas. Si aparecen duplicados entre splits, resolverlos antes del entrenamiento, mantener grupos completos y documentar exclusiones. Antes de congelar, para 5B comprobar que cada plaza de val/test tiene una referencia libre disponible en train; conservarla aunque quede fuera del cupo inicial de recortes y contabilizarla como dato de calibración de train. Si no existe, limitar la selección común a plazas con cobertura y registrar exclusiones, sin buscar referencias en val/test. Revalidar clases y climas tras este filtro. Guardar el manifiesto final y su huella.

**Aceptación y verificación:**

- [ ] Fixture de imagen/polígono verifica dimensiones, máscara, límites y rechazo de recortes vacíos.
- [ ] Todos los paths del manifiesto existen, se decodifican y tienen etiqueta válida; hashes duplicados entre splits quedan resueltos.
- [ ] Reejecutar reutiliza la preparación compatible y no altera splits ni sobrescribe datos de otro experimento.

**Checkpoint de datos:** cerrar tareas 1–4 antes de entrenar; confirmar cobertura y galería de geometría. La extracción no necesita cargar el dataset entero en RAM.

### Tarea 5A — Alternativa HOG + HSV + SVM, solo con respaldo académico

**Dependencias:** 4 y confirmación académica. **Artefactos:** modelo clásico, configuración y ensayos de validación.

Usar `cv2.HOGDescriptor`: ventana 128×128, bloque 16×16, stride 8×8, celda 8×8 y 9 bins. Extraer HOG en gris y concatenar un histograma HSV conjunto normalizado, con bins iniciales `(8, 8, 8)` y rangos OpenCV adecuados a imágenes de 8 bits: H `[0,180)`, S/V `[0,256)`. La entrada contractual es RGB; convertir explícitamente a gris/HSV sin intercambiar BGR.

Entrenar `Pipeline(StandardScaler(), LinearSVC(...))`. El scaler se ajusta solo con train. Evaluar `C ∈ {0.1, 1, 10}` y filtro gaussiano ausente o 3×3; no agregar búsquedas extensas. Seleccionar por F1 de ocupado en validación, con desempate determinista documentado. Registrar advertencias de convergencia y corregirlas antes de dar el entrenamiento por válido.

Usar `decision_function` como puntuación, con umbral inicial 0. No llamarla probabilidad. Guardar pipeline con joblib y parámetros del extractor en JSON. Mostrar histograma y mapa de magnitud de gradiente como apoyo visual, etiquetándolo correctamente: no llamarlo reconstrucción de HOG si no lo es.

**Aceptación y verificación:**

- [ ] El extractor devuelve vectores finitos y de tamaño fijo para todos los recortes; una prueba sintética detecta errores de canales.
- [ ] Scaler/clasificador solo se ajustan en train; tabla de ensayos y selección usa exclusivamente val.
- [ ] Guardar y recargar conserva las predicciones de una pequeña muestra de validación.

### Tarea 5B — Método clásico principal por referencia vacía

**Dependencias:** 4, incluida cobertura de referencias verificada antes de congelar test. Ejecutar esta ruta por defecto; omitirla si se elige 5A con respaldo académico. **Artefactos:** referencias por plaza, configuración y ensayos.

Para cada `(camera_id, space_id)` obtener una referencia libre exclusivamente de train, usando una regla reproducible fijada previamente. Aplicar el mismo recorte/máscara, redimensionado, gris y suavizado a referencia y muestra. Calcular `absdiff`, umbral de intensidad y apertura/cierre morfológicos. Dividir los píxeles cambiados por el área válida de la máscara, excluyendo el relleno negro, y clasificar ocupado si `R > tau`.

Ajustar el umbral de intensidad y `tau` con una cuadrícula pequeña declarada antes de mirar test. Guardar las referencias y parámetros. Si faltan referencias para plazas de val/test, no usar etiquetas de esos splits para crearlas. Esta condición debe resolverse en la tarea 4, antes de congelar el test: limitar ambos métodos a plazas con referencia de train y documentar cobertura, o definir calibración externa independiente. No eliminar ejemplos solo del test clásico.

**Aceptación y verificación:**

- [ ] Cada plaza evaluada tiene referencia trazable a train y ambos modelos usan el mismo test.
- [ ] Una imagen idéntica a la referencia produce diferencia nula; un cambio sintético altera `R`; el denominador siempre es positivo.
- [ ] Serializar y recargar reproduce decisiones; mostrar referencia, diferencia y máscara para casos reales.

### Tarea 6 — MobileNetV2 y entrenamiento inicial

**Dependencias:** 4. **Artefactos:** modelo `.keras`, historial y configuración.

Construir un loader que lea RGB y redimensione a 224×224. Entregar valores float en `[0,255]` a `mobilenet_v2.preprocess_input`, que los transforma al rango esperado; no dividir antes por 255. Usar `MobileNetV2(weights="imagenet", include_top=False)`, base congelada, `GlobalAveragePooling2D` y `Dense(1, activation="sigmoid")`. Véase la [API oficial de MobileNetV2](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2).

Explicar arquitectura frente a pesos preentrenados, extractor congelado y fine-tuning, apoyándose en las diapositivas 13, 23–24 y 29–35 de Transfer Learning. Mostrar resumen del modelo, parámetros totales, entrenables y no entrenables; explicar cómo GAP reduce las dimensiones espaciales antes de la salida binaria.

Aplicar brillo/contraste/traslación leves solo en train, con magnitudes explícitas y rango de valores controlado. Verificar visualmente que la traslación no elimine el vehículo o la evidencia de ocupación: debe conservar la etiqueta, como indican las diapositivas 38–40. No usar shuffle ni augmentation en val/test. No cachear todas las imágenes expandidas en RAM sin medir su tamaño.

Entrenar con Adam `1e-3`, binary cross-entropy, batch 16 inicial y máximo 20 épocas, `EarlyStopping` sobre `val_loss` con paciencia 4 y restauración de mejores pesos, y checkpoint compatible. Calcular F1 de validación en cada época o al evaluar checkpoints, indicando cómo se selecciona el final. Mantener inicialmente umbral CNN 0.5; cualquier ajuste debe hacerse solo con val. Si se usan pesos de clase, calcularlos únicamente de train.

La primera carga de ImageNet necesita acceso a los pesos o caché local. Si no está disponible, informar el bloqueo; no cambiar silenciosamente a pesos aleatorios y llamarlo transfer learning.

Fine-tuning opcional: descongelar un bloque final, mantener BatchNorm en inferencia, recompilar con LR `1e-5` y comparar contra fase A solo con val. El manejo de capas congeladas y BatchNorm se fundamenta en la [guía de transfer learning de Keras](https://keras.io/guides/transfer_learning/).

**Aceptación y verificación:**

- [ ] Un lote de prueba tiene shape `(B,224,224,3)`, etiquetas correctas y salida `(B,1)` finita en `[0,1]`.
- [ ] La prueba rápida entrena y guarda el modelo; no se usa como evidencia final. Train es el único conjunto aumentado. Comprobar antes/después de un paso que la base congelada, incluidas estadísticas BatchNorm, no cambia y que la cabeza tiene pesos entrenables.
- [ ] Recargar `.keras` reproduce puntuaciones de validación dentro de una tolerancia numérica documentada y no depende de funciones ocultas.

**Checkpoint de modelos:** ambos enfoques están entrenados, serializados y seleccionados mediante val; congelar configuración y umbrales antes de evaluar test. No exigir fine-tuning para cerrar esta fase.

### Tarea 7 — Evaluación común global y por clima

**Dependencias:** 5A o 5B, y 6. **Artefactos:** predictions_test, metrics y figuras.

Predecir sobre el mismo manifiesto de test con ambos modelos y unir por `sample_id`, con validación de relación uno a uno. Guardar etiqueta real, clima, cámara, grupo, puntuaciones y etiquetas predichas. No descartar filas sin dejar evidencia; fallar si un método no predice toda la muestra común.

Calcular precision, recall, F1 de ocupado, macro-F1 y accuracy, globalmente y para cloudy/sunny/rainy, junto con `N`, soporte por clase y matrices con orden `[0,1]`. Fijar `zero_division=0` y advertir grupos sin soporte en vez de interpretar sus métricas como evidencia sólida. En la matriz, `TN=cm[0,0]`, `FP=cm[0,1]`, `FN=cm[1,0]`, `TP=cm[1,1]`.

No incorporar IoU, Dice o mAP como métricas principales: se predice una etiqueta por plaza, no una máscara ni una caja. El polígono XML es una región de entrada anotada, no una segmentación predicha.

No reentrenar tras observar test. Si se descubre un error de implementación, documentar la corrección y la exposición previa al test; no presentar la repetición como evaluación inédita.

**Aceptación y verificación:**

- [ ] Los IDs predichos por ambos métodos coinciden exactamente con test y las matrices suman su `N`.
- [ ] Fixture `y_true=[0,0,1,1]`, `y_pred=[0,1,0,1]` devuelve TN=FP=FN=TP=1 y accuracy/F1=0.5.
- [ ] Hay ocho filas principales de resultados: dos métodos × global y tres climas, con soporte y macro-F1 adicional.

### Tarea 8 — Latencia y recursos

**Dependencias:** modelos congelados y 7. **Artefactos:** costs y gráficos.

Registrar tiempos de inventario, extracción, características y entrenamiento por separado usando reloj monotónico. Distinguir entrenamiento del modelo elegido y costo total de búsqueda. Para latencia, cargar modelos antes de medir, usar CPU/CPU y lote 1, calentar cada pipeline y medir varias repeticiones sobre la misma selección fija de test.

Fijar un protocolo concreto: hasta 100 recortes seleccionados con semilla, 10 calentamientos por modelo y 5 repeticiones por imagen. Incluir conversión/redimensionado, extracción de características y clasificación desde la misma imagen RGB en memoria; excluir lectura de disco y carga de pesos. Informar media, mediana y p95 en ms/imagen, hardware y número de mediciones. No mezclar throughput por batch con latencia individual.

Si se mide GPU, hacerlo en otra fila y materializar la salida —por ejemplo con `.numpy()`— antes de detener el reloj. Registrar bytes de los artefactos necesarios para inferir, RAM/VRAM si se puede medir, y método/alcance de la medición. Comparar también número de imágenes etiquetadas, plazas y referencias de calibración requeridas; distinguir datos locales del preentrenamiento externo en ImageNet. No afirmar que un método necesita menos datos a partir de un único tamaño de muestra: esa afirmación requeriría un experimento adicional, no obligatorio. `tracemalloc` no representa toda la memoria nativa de TensorFlow/OpenCV; no reportarla como RAM total. Usar `no medido` cuando no haya una medición válida.

**Aceptación y verificación:**

- [ ] Tiempos positivos, mismas entradas, lote y frontera de medición en la comparación CPU/CPU.
- [ ] Tabla incluye preparación, entrenamiento, inferencia, tamaño y memoria medida o explícitamente pendiente.
- [ ] Registrar el costo humano cualitativamente, sin inventar horas ni atribuir velocidad superior sin datos.

### Tarea 9 — Explicabilidad y errores

**Dependencias:** 7. **Artefactos:** galería, mapas y discusión en el notebook.

Seleccionar reproduciblemente casos donde ambos aciertan, ambos fallan y solo uno acierta; incluir climas distintos cuando existan. Si una categoría está vacía, indicarlo. Mostrar original, etiqueta, predicciones y puntuaciones, distinguiendo margen SVM de probabilidad CNN.

Introducir la relación entre GAP y Class Activation Maps, tema de Semana 10.0. Distinguir CAM, basado en pesos del clasificador bajo una arquitectura compatible, de Grad-CAM, basado en gradientes. No presentarlos como sinónimos ni afirmar que Grad-CAM se desarrolló en esas diapositivas: su requisito procede del enunciado §3.F y la propuesta. No hace falta implementar ambos.

Para Grad-CAM, construir un grafo con acceso a la última activación espacial de MobileNetV2 y la salida; comprobar gradientes conectados antes de generar la galería. Para clasificación sigmoide usar como objetivo la puntuación de ocupado `p` o la de libre `1-p`, no buscar una segunda neurona inexistente. Calcular gradientes, promedio espacial de pesos, combinación y ReLU; normalizar con protección cuando el máximo sea cero. Identificar clase objetivo y capa utilizada. Adaptar el [ejemplo oficial de Grad-CAM](https://keras.io/examples/vision/grad_cam/) a la salida binaria y al grafo concreto, sin copiar supuestos multiclase.

Complementar con histograma/gradientes del clásico o máscaras de referencia. Interpretar sombras, reflejos, pavimento, perspectiva y oclusión; Grad-CAM no demuestra causalidad.

**Aceptación y verificación:**

- [ ] Mapas finitos, gradientes no desconectados y manejo explícito de mapa nulo.
- [ ] Las categorías de la galería coinciden con las predicciones guardadas, sin elegir ejemplos ficticios.
- [ ] La discusión reconoce correlación temporal, cámaras fijas y límites de generalización.

### Tarea 10 — Solo evaluación, reproducción y entrega

**Dependencias:** 8 y 9. **Artefactos:** notebook final ejecutado, dependencias y resultados coherentes.

Implementar `MODE="evaluate"`: cargar manifiesto, configuración y modelos; comprobar compatibilidad y regenerar predicciones, métricas y figuras sin ajustar modelos ni regenerar splits. Requiere los recortes preparados o reconstruirlos desde el TAR usando la selección congelada, sin remuestrear. Si falta un artefacto, mostrar cómo generarlo; no iniciar entrenamiento automáticamente.

Redactar conclusiones basadas en tablas reales y responder la pregunta de investigación por clima y costo. Incluir fuentes, atribución/licencia verificada y limitaciones. La propuesta atribuye CC BY 4.0 a PKLot; contrastar esa información con `licence`, `readme.txt` y la fuente oficial antes de redistribuir datos. No afirmar que se verificó la licencia si solo se copió la propuesta.

**Aceptación y verificación:**

- [ ] Reiniciar kernel y ejecutar todas las celdas en orden, tanto para el flujo de entrenamiento como para solo evaluación; documentar si alguno no se pudo completar.
- [ ] Solo evaluación reproduce métricas desde los mismos modelos y datos, sin acceder a funciones `fit` ni cambiar hashes de modelos/manifiesto.
- [ ] La entrega contiene parámetros, versiones, pesos y procedimientos necesarios; las conclusiones no incluyen resultados pendientes como hechos.

Para verificación automatizada, ejecutar desde la raíz una vez configurado el modo y con un timeout adecuado al equipo:

```bash
jupyter nbconvert --to notebook --execute proyecto_final.ipynb --output proyecto_final_verificado.ipynb --ExecutePreprocessor.timeout=1800
```

Ese timeout es por celda y es ajustable; un timeout no justifica saltar entrenamiento y presentar el notebook como validado. Evitar guardar imágenes enormes o salidas repetitivas innecesarias.

## 6. Orden de trabajo y criterio de cierre

```text
1 → 2 → 3 → 4 → {5A o 5B, 6} → 7 → {8, 9} → 10
```

Las ramas indican dependencias, no una obligación de lanzar agentes paralelos. Si trabajan varios agentes, compartir primero el manifiesto congelado y los contratos, y asignar un único integrador del `.ipynb` para evitar sobrescrituras de celdas.

### Lista final de aceptación

- [ ] Notebook autocontenido, explicaciones en español y ejecución secuencial.
- [ ] Clasificación binaria sobre plazas conocidas; no se añadió detección automática.
- [ ] Referencia vacía con umbralización/morfología, o HOG/SVM con respaldo académico documentado, y MobileNetV2 preentrenada, con código de entrenamiento.
- [ ] Trazabilidad XML → fotografía → plaza → recorte, selección reproducible y test congelado.
- [ ] Sin cruce de grupos entre splits, sin ajuste con test y sin augmentation en val/test.
- [ ] Misma muestra de test para ambos métodos y resultados separados por los tres climas.
- [ ] Métricas globales/por clima, matrices, costos, galería y Grad-CAM.
- [ ] Modelos recargables, manifiesto y modo solo evaluación probado.
- [ ] Conclusiones derivadas de mediciones y limitaciones explícitas.

**Detener la implementación cuando se cumpla esta lista.** No añadir interfaces web, YOLO, búsquedas extensas, más arquitecturas ni pruebas entre cámaras para aparentar mayor alcance.

## 7. Validación contra `teoria` y el enunciado del curso

### Alcance de la revisión

Se revisó el texto extraíble de las **nueve presentaciones (394 diapositivas)** de `teoria/` y el enunciado local `Trabajo final - Procesamiento de Imágenes 2026-2.pdf`. Los números de diapositiva corresponden al orden en el archivo. La revisión no incluye OCR de capturas, fórmulas incrustadas como imágenes, videos ni explicaciones orales: «sin evidencia explícita» no significa «prohibido» o «nunca enseñado».

### Matriz de correspondencia

| Material local y ubicación | Evidencia encontrada | Decisión para el notebook |
|---|---|---|
| `Transfer Learning y fine-tuning.pptx`, diap. 13–24 | Arquitectura frente a pesos; red preentrenada y extractor congelado | Mantener transferencia con base congelada y explicar estos conceptos |
| Mismo archivo, diap. 29–35 | Fine-tuning, entrenamiento en dos etapas, menor LR, recompilación y BatchNorm | Mantener fine-tuning opcional y sus precauciones |
| Mismo archivo, diap. 36 | MobileNetV2 como alternativa compacta para recursos limitados | Elección directamente respaldada; no sustituir arquitectura |
| Mismo archivo, diap. 38–40 | Transformaciones plausibles que conservan significado; augmentation solo en train | Añadir revisión visual de conservación de ocupación |
| Mismo archivo, diap. 41–46 | Comparación justa, costo, transferencia negativa y ausencia de superioridad garantizada | No afirmar ventajas antes de medir; clásico/CNN no aísla el efecto causal del preentrenamiento |
| `Semana 10.0 - Principios de Arquitecturas Convolucionales_ Resnets, Global Average Pooling y Class Activation Maps (1).pptx`, diap. 1, 13–19 y 23–25 | Redes residuales, GAP y tema de mapas de activación; diap. 25 enlaza localización con GAP | Explicar GAP y vínculo con CAM; distinguir Grad-CAM, requerido por el enunciado cuando sea compatible |
| `Semana 10.2 - Principios de Arquitecturas Convolucionales_ DenseNets (1).pptx`, diap. 4–6 y 9–17 | Operaciones, parámetros, conexiones aditivas frente a concatenación | Reforzar reporte de recursos; no sumar DenseNet como tercer modelo |
| `12.1. Segmentación Semántica.pptx`, diap. 3, 14 y 49–61 | Etiqueta por píxel, U-Net e IoU | No convertir la tarea a segmentación ni evaluar etiquetas por plaza con IoU/Dice |
| `12.2. Detección de objetos.pptx`, diap. 17–30 y 45–60 | Clasificación frente a localización, R-CNN y NMS | Mantener regiones dadas por XML; no añadir detector de vehículos |
| `13.1. Detección de objetos Parte II.pptx`, diap. 3–13 y 15–21 | Familia R-CNN, AP/IoU, YOLO y detectores | No añadir YOLO ni mAP: resuelven/evalúan otra tarea |
| `Deep Learning en Imágenes con GANs y Modelos de Difusión - Parte I.pptx`, diap. 2, 13–15 y 32–47 | Autoencoders y VAE | Fuera del alcance; no añadir reconstrucción o generación de datos |
| `Deep Learning en Imágenes con GANs y Modelos de Difusión - Parte II.pptx`, diap. 2–3, 31–43 y 44–73 | GAN, pérdida adversaria y aplicaciones | No entrenar GAN ni fabricar lluvia para completar condiciones reales |
| `Deep Learning en Imágenes con GANs y Modelos de Difusión - Parte III.pptx`, diap. 2 y 7–20 | SRGAN, reconstrucción, PSNR, Pixel Shuffle y PReLU | No añadir superresolución ni PSNR a clasificación |
| Las nueve presentaciones: texto extraíble | Sin menciones explícitas encontradas de HOG, SVM o LBP; tampoco desarrollan umbralización/morfología en ese texto | No afirmar cobertura clásica a partir de esta carpeta; usar el enunciado como respaldo de técnicas admitidas |
| Enunciado PDF, §3.B | Enumera umbralización y morfología; condiciona clasificación con características manuales a que se haya abordado en clase | Priorizar 5B; mantener 5A condicionada a evidencia/confirmación |
| Enunciado PDF, §2 y §3.C–F | Permite regiones delimitadas, exige un clásico y un profundo, misma tarea/test, tres condiciones y Grad-CAM compatible | Alcance central válido; no exige implementar todos los temas de la carpeta |

Los títulos de las presentaciones de GAN mencionan difusión, pero el texto revisado desarrolla principalmente autoencoders, VAE, GAN y SRGAN. No inferir cobertura técnica detallada de difusión solo por el nombre del archivo.

### Cambios derivados de la revisión

1. **Priorizar 5B**, conservando 5A condicionada a respaldo académico. Actualizar estructura de modelos, contratos, dependencias y checklist.
2. **Verificar referencias vacías en tarea 4**, antes de congelar test, para evitar descubrir demasiado tarde plazas sin calibración.
3. **Conservar MobileNetV2, transferencia y fine-tuning opcional**, con respaldo específico; añadir explicación de GAP, parámetros y comprobación de base congelada.
4. **Precisar CAM frente a Grad-CAM** y la procedencia del requisito. Mantener una sola técnica implementada: Grad-CAM.
5. **Precisar métricas y costos**: no trasladar IoU/mAP/PSNR desde otras tareas; contabilizar calibración y separar preentrenamiento externo de datos locales.
6. **Mantener estrategia del comprimido, splits por sesión, tres climas y test común**: la teoría y el enunciado no requieren cambios.

**Resultado:** el diseño está alineado con las evidencias disponibles del curso. Esta revisión documental no certifica ejecución, desempeño ni aprobación docente de HOG/SVM. La propuesta original se conserva sin cambios; esta sección registra los ajustes para implementarla.
