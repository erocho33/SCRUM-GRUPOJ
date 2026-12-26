# Plan de pruebas funcionales y pruebas automatizadas

Historia de usuario: **#31 Plan de Pruebas Funcionales y Pruebas Automatizadas** (sprint *Práctica 5*).
Responsable: Ander Gravato Rodelgo.

## 1. Funcionalidades clave a probar

Se han revisado las historias de usuario implementadas y estas son las funcionalidades que deben probarse antes de la release:

| ID | Funcionalidad | Módulo |
|---|---|---|
| F1 | Carga de datos desde CSV | `src/data_loader.py` |
| F2 | Preprocesado de datos (fechas, duplicados, valores inexistentes) | `src/data_loader.py` |
| F3 | Ingeniería de características (calendario, rezagos, medias móviles) | `src/features.py` |
| F4 | Creación y entrenamiento de modelos de predicción y sus métricas | `src/models.py` |
| F5 | Predicciones con modelos creados o cargados | `src/models.py`, `src/model_io.py` |
| F6 | Guardado del modelo y recuperación desde disco | `src/model_io.py` |
| F7 | Activación del modelo en explotación y reentrenamiento con un CSV nuevo | `src/model_lifecycle.py` |
| F8 | Interfaz gráfica (carga, entrenamiento, optimización, guardado, carga y activación) | `src/gui.py`, `src/pantalla_optimizar.py` |
| F9 | Información del modelo y curva de demanda prevista | `src/model_info.py`, `src/forecast.py` |
| F10 | Ventanas incrementales y optimización de hiperparámetros | `src/ventanas.py`, `src/optimizer.py` |

## 2. Pruebas automatizadas (Pytest)

Se ejecutan con `pytest -v` y, de forma automática, en GitHub Actions en cada push o Pull Request a `main`/`develop` que modifique `src/` o `tests/`.

**Leyenda:** (+) escenario positivo · (−) escenario negativo / manejo de errores.

### F1–F2 · Carga y preprocesado (`tests/test_data_loader.py`, `tests/test_flujo_usuario.py`)

| ID | Acción del usuario | Resultado esperado | Tipo | Test |
|---|---|---|---|---|
| A01 | Cargar un CSV válido de 240 registros horarios | Se cargan 240 filas con columnas `fecha` y `demanda` | + | `test_carga_csv_correcto` |
| A02 | Cargar un CSV separado por `;` (formato habitual de REE) | Se detecta el separador y se carga | + | `test_carga_csv_con_punto_y_coma` |
| A03 | Cargar un CSV sin las columnas `fecha`/`demanda` | Error `ValueError` con mensaje claro | − | `test_csv_sin_columnas_obligatorias_da_error` |
| A04 | Cargar un CSV desordenado y con una fecha duplicada | Se ordena por fecha y se elimina el duplicado | + | `test_quita_duplicados_y_ordena` |
| A05 | Cargar un CSV con un valor de demanda vacío | El hueco se rellena por interpolación lineal | + | `test_rellena_huecos_de_demanda` |
| A06 | Cargar un CSV con texto en la columna de demanda | El valor se trata como nulo y se rellena | − | `test_csv_con_demanda_no_numerica_se_limpia` |
| A07 | Cargar un archivo binario con extensión `.csv` | La carga falla con un error | − | `test_cargar_archivo_que_no_es_csv_da_error` |
| A08 | Dividir los datos en entrenamiento y validación | Se respeta el orden temporal y no se pierde ninguna fila | + | `test_split_respeta_el_orden_temporal` |
| A09 | Dividir con una proporción de validación del 90 % | Error `ValueError` | − | `test_split_con_ratio_invalido_da_error` |

### F3 · Características (`tests/test_features.py`, `tests/test_data_loader.py`)

| ID | Acción | Resultado esperado | Tipo | Test |
|---|---|---|---|---|
| A10 | Generar variables de calendario | Hora 0–23, día 0–6, fin de semana 0/1 | + | `test_variables_de_calendario` |
| A11 | Generar el rezago de 1 hora | `lag_1` es la demanda de la hora anterior | + | `test_lag_1_es_el_valor_anterior` |
| A12 | Generar la media móvil de 3 horas | No incluye el valor actual (sin fuga de datos) | + | `test_media_movil_no_usa_el_valor_actual` |
| A13 | Preparar datos para horizonte corto | Rezagos cortos y sin nulos | + | `test_build_features_horizonte_corto` |
| A14 | Preparar datos para horizonte medio | Rezagos semanales (`lag_168`) | + | `test_build_features_horizonte_medio` |
| A15 | Generar todas las características | No quedan valores nulos | + | `test_create_time_features_no_deja_nulos` |

### F4–F5 · Modelos, métricas y predicciones (`tests/test_models.py`, `tests/test_flujo_usuario.py`)

| ID | Acción | Resultado esperado | Tipo | Test |
|---|---|---|---|---|
| A16 | Calcular métricas de una predicción perfecta | MAE, RMSE y MAPE = 0 | + | `test_metricas_prediccion_perfecta` |
| A17 | Calcular el MAPE con errores conocidos del 10 % | MAPE = 10 % | + | `test_mape_se_calcula_bien` |
| A18 | Entrenar Regresión Lineal y Ridge | Dos modelos entrenados, resultados ordenados por MAPE | + | `test_entrena_modelos_y_ordena_por_mape` |
| A19 | Entrenar un modelo que no existe | Error `ValueError` | − | `test_modelo_desconocido_da_error` |
| A20 | Pulsar entrenar sin elegir modelos | Error `ValueError` | − | `test_lista_vacia_da_error` |
| A21 | Predecir con datos a los que les falta una variable | Error `ValueError` | − | `test_prediccion_con_columnas_incorrectas_da_error` |
| A22 | Entrenar con el CSV real de REE (`data/demanda_ree.csv`) | Predicción para todo el periodo de validación y MAPE < 5 % | + | `test_entrenar_con_datos_reales_de_ree` |

### F6 · Guardado y carga de modelos (`tests/test_model_io.py`, `tests/test_flujo_usuario.py`)

| ID | Acción | Resultado esperado | Tipo | Test |
|---|---|---|---|---|
| A23 | Guardar en `.joblib` y volver a cargar | El modelo predice igual y conserva nombre y métricas | + | `test_guardar_y_cargar_joblib` |
| A24 | Guardar en `.pkl` y volver a cargar | Se carga con formato `pickle` | + | `test_guardar_y_cargar_pickle` |
| A25 | Guardar sin poner extensión | Se guarda como `.joblib` | + | `test_sin_extension_se_guarda_como_joblib` |
| A26 | Flujo completo: CSV → entrenar → guardar → cargar → predecir | El modelo cargado predice exactamente lo mismo que el original | + | `test_flujo_completo_cargar_entrenar_guardar_cargar_predecir` |
| A27 | Intentar guardar algo que no es un modelo | `ModelSerializationError` | − | `test_no_guarda_objetos_sin_predict` |
| A28 | Guardar con extensión `.txt` | `ModelSerializationError` | − | `test_extension_no_soportada` |
| A29 | Cargar un modelo que no existe | `ModelLoadError` | − | `test_cargar_archivo_que_no_existe` |
| A30 | Cargar un archivo de modelo vacío | `ModelLoadError` | − | `test_cargar_archivo_vacio` |
| A31 | Cargar un archivo de modelo corrupto | `ModelLoadError` | − | `test_cargar_archivo_corrupto` |
| A32 | Elegir un CSV en lugar de un modelo al cargar | `ModelLoadError` | − | `test_cargar_modelo_desde_csv_en_vez_de_modelo_da_error` |
| A33 | Listar los modelos guardados en una carpeta | Solo aparecen `.joblib` y `.pkl` | + | `test_listar_modelos_guardados` |

### F7 · Activación y reentrenamiento (`tests/test_model_lifecycle.py`, `tests/test_flujo_usuario.py`)

| ID | Acción | Resultado esperado | Tipo | Test |
|---|---|---|---|---|
| A34 | Activar un modelo guardado | Se crea el registro del modelo activo y se puede recuperar | + | `test_activar_un_modelo` |
| A35 | Activar un segundo modelo | El anterior pasa al historial | + | `test_activar_otro_guarda_historial` |
| A36 | Activar un modelo que no existe | `ModelActivationError` | − | `test_activar_modelo_inexistente_da_error` |
| A37 | Desactivar el modelo activo | Deja de haber modelo activo | + | `test_desactivar_modelo` |
| A38 | Reentrenar un modelo con un CSV nuevo | Se obtiene y guarda un modelo reentrenado | + | `test_reentrenar_modelo_con_nuevo_csv` |
| A39 | Reentrenar con un CSV que no existe | `ModelRetrainingError` | − | `test_reentrenar_con_csv_inexistente_da_error` |

### F9–F10 · Información, curva prevista y optimización

Estas pruebas se añadieron después, con las tareas #36, #43, #47, #48 y #49. Están en `tests/test_model_info.py`, `tests/test_forecast.py`, `tests/test_ventanas.py`, `tests/test_optimizer.py` y `tests/test_optimizar_ventanas.py`.

## 3. Pruebas manuales de la interfaz gráfica (F8)

Arrancar la aplicación con `python -m src.gui` y seguir los pasos. Anotar el resultado obtenido (OK / FALLO y qué pasa).

| ID | Acciones del usuario | Resultado esperado | Resultado obtenido |
|---|---|---|---|
| M01 | Abrir la aplicación | Se abre la ventana con el menú de pantallas | OK. Las pantallas 3. Visualizar y 4. Optimizar aparecen desactivadas |
| M02 | *1. Datos* → *Cargar CSV* → `data/demanda_ree.csv` | "✔ Archivo válido: demanda_ree.csv (4382 registros)" y vista previa | OK. Muestra "✔ Archivo válido: demanda_ree.csv (4382 registros)" y la vista previa con las columnas fecha y demanda |
| M03 | *1. Datos* → *Cargar CSV* → `data/Dataset_Prevision_Demanda.csv` (dataset del cliente) | El archivo se carga | FALLO (E3). Muestra "✖ CSV inválido" y la ventana "El CSV debe contener las columnas 'fecha' y 'demanda'. Columnas detectadas: ['hora', 'real', 'prevista', 'programada']". La aplicación no se cierra |
| M04 | *Cargar CSV* con un archivo sin columnas válidas | "✖ CSV inválido" y ventana de error | OK. Con `requirements.txt` muestra "✖ CSV inválido" y una ventana de error; la aplicación no se cierra. Mejora: el mensaje muestra el error técnico de pandas en inglés ("Expected 7 fields in line 10, saw 8") |
| M05 | *2. Entrenar* sin haber cargado un CSV | Aviso "Debes cargar un CSV válido antes de entrenar" | OK. El botón Entrenar aparece desactivado y se muestra "⚠ Carga primero un CSV válido en '1. Datos' para habilitar el entrenamiento". Se observa además el fallo E5: se ofrecen ARIMA y Red Neuronal (MLP), que no están implementados en src/models.py |
| M06 | *2. Entrenar* con CSV cargado y ningún modelo marcado | Aviso "Selecciona al menos un modelo" | OK. Con "Dataset listo: demanda_ree.csv (4382 filas)" y sin modelos marcados, al pulsar Entrenar aparece la ventana "Sin modelos: Selecciona al menos un modelo antes de pulsar Entrenar." |
| M07 | *2. Entrenar* con CSV cargado, *Random Forest* marcado → *Entrenar* | Se entrena Random Forest y se muestran sus métricas reales (MAE, RMSE, MAPE) | FALLO (E4). Instantáneo; solo muestra "Se han preparado 1 modelo(s) en memoria: • Random Forest" sin ninguna métrica. La interfaz no llama a src/models.py: crea un DummyRegressor que predice la media |
| M08 | Ver la gráfica de demanda real frente a predicha | Se muestra una gráfica con las dos curvas | FALLO (E6). La pestaña "3. Visualizar" está desactivada; no existe ninguna gráfica de predicción frente a demanda real |
| M09 | *5. Modelos* → elegir el modelo entrenado → *Guardar modelo* (`.joblib`) | Mensaje de guardado y archivo nuevo en `models/` | OK. Muestra "El modelo se ha guardado correctamente en: ...\SCRUM-GRUPOJ\models\modelo_demanda_v1.joblib" |
| M10 | *5. Modelos* → *Cargar modelo…* → elegir el `.joblib` guardado | "✔ Cargado" y se muestran sus metadatos | OK. Muestra "Modelo cargado correctamente" y los metadatos. Confirma el fallo E4: el modelo "Random Forest entrenado desde GUI" es en realidad un DummyRegressor (strategy: mean) con métricas falsas MAE 0.0 y RMSE 0.0 |
| M11 | *Cargar modelo…* → elegir un archivo `.csv` | Ventana de error, la aplicación no se cierra | OK. Muestra "Formato de archivo '.csv' no soportado. Formatos válidos: .joblib, .pickle, .pkl. La aplicación continúa operativa." y el modelo cargado anteriormente se mantiene en memoria |
| M12 | *Activar modelo cargado* | El recuadro "MODELO ACTIVO EN EXPLOTACIÓN" muestra el modelo | OK. Muestra "El modelo 'modelo_demanda_v1' ha pasado a ser el modelo activo en explotación" y el recuadro cambia a "modelo_demanda_v1 [] — (modelo_demanda_v1.joblib)". Detalle menor: aparecen corchetes vacíos "[]" donde debería mostrarse el tipo de modelo |
| M13 | *Activar modelo cargado* sin haber cargado ninguno | Aviso indicando que primero hay que cargar un modelo | OK. El botón "Activar modelo cargado" aparece desactivado y el texto indica "Ningún archivo cargado en memoria" |

**Resumen de las pruebas manuales:** 13 pruebas · 10 OK · 3 FALLO (M03, M07, M08). Los fallos corresponden a E3, E4 y E6 del apartado 4.

### Repetición de pruebas tras corregir E4 y E5

Después de la tarea #34 (PR #13), que conecta el botón *Entrenar* con `src/models.py`, se repitieron las pruebas afectadas con `data/demanda_ree.csv`:

| ID | Resultado obtenido |
|---|---|
| M05 | OK. La pantalla *2. Entrenar* ofrece Regresión Lineal, Ridge Regression, Random Forest y Gradient Boosting, que son los modelos de `src/models.py` |
| M07 | OK. Con los cuatro modelos marcados se entrenan con 3486 registros y se prueban con 872. La tabla de métricas muestra, de mejor a peor: Gradient Boosting (MAE 417,1 · RMSE 559,6 · MAPE 1,36 %), Random Forest (1,51 %), Regresión Lineal (1,78 %) y Ridge Regression (1,78 %) |
| M10 | OK. Al cargar el modelo guardado, el método predictivo es `GradientBoostingRegressor` con sus hiperparámetros reales y las métricas MAE 417,1, RMSE 559,58 y MAPE 1,356 % |

Con esta corrección quedan 11 de 13 pruebas manuales en OK; solo siguen fallando M03 (E3) y M08 (E6).

Después de la tarea #33 (PR #17) y de su corrección (PR #18), M03 también está en OK: `Dataset_Prevision_Demanda.csv` se carga con 114048 registros, usando `hora` como entrada y `real` como salida. Solo falla M08 (E6).

## 4. Fallos detectados

| ID | Fallo | Cómo se detectó | Estado |
|---|---|---|---|
| E1 | `retrain_model_from_csv` fallaba siempre con modelos entrenados con DataFrames: `The truth value of an array with more than one element is ambiguous`. Se usaba `feature_names_in_` (array de NumPy) dentro de un `or`. | Test A38 en rojo en GitHub Actions | Corregido en `src/model_lifecycle.py` |
| E2 | Uso de `Series.dt.dayofweek`, obsoleto en pandas (18 avisos `Pandas4Warning`). Dejará de funcionar en una versión futura de pandas. | Avisos en la ejecución de pytest | Corregido: `day_of_week` en `data_loader.py` y `features.py` |
| E3 | La interfaz no carga los datasets del cliente (`Dataset_Prevision_Demanda.csv`, columnas `hora, real, prevista, programada`): solo acepta `fecha, demanda`. | Prueba manual M03 | Corregido en la tarea #33 (PR #17): se eligen las columnas de entrada y salida |
| E4 | El botón *Entrenar* de la interfaz no usa `src/models.py`: crea un `DummyRegressor` que predice la media y muestra métricas falsas (MAE = 0, RMSE = 0). | Revisión de código y prueba manual M07 | Corregido en la tarea #34 (PR #13) |
| E5 | La interfaz ofrece *ARIMA* y *Red Neuronal (MLP)*, que no existen en `src/models.py`; y `src/models.py` tiene *Ridge* y *Gradient Boosting*, que no salen en la interfaz. | Revisión de código | Corregido en la tarea #34 (PR #13): la interfaz ofrece los modelos de `src/models.py` |
| E6 | No hay visualización gráfica de predicción frente a demanda real. | Prueba manual M08 | Pendiente |
| E7 | El preprocesado rellena huecos por interpolación lineal; no hay opción de rellenar con media o mediana como pide la historia #31. | Revisión frente a los criterios de aceptación | Pendiente |
| E8 | Al cargar un archivo que no es CSV, el mensaje muestra el error técnico de pandas en inglés ("Expected 7 fields in line 10, saw 8") en lugar de un mensaje claro para el usuario. | Prueba manual M04 | Pendiente (mejora de usabilidad) |
| E9 | El recuadro de modelo activo muestra corchetes vacíos "[]" donde debería aparecer el tipo de modelo. | Prueba manual M12 | Pendiente (menor) |
| E10 | Al fusionar el PR #17 se perdió el código que entrena los modelos y el botón *Entrenar* daba error siempre. Los tests no lo detectaron porque ninguno prueba la interfaz. | Prueba manual después de fusionar | Corregido en el PR #18 |

## 5. Informe de resultados

**Pruebas automatizadas** (última ejecución en GitHub Actions, Python 3.12):

- 39 pruebas: 39 superadas, 0 fallidas.
- Cobertura: 95–96 % en `data_loader.py`, `features.py` y `models.py`; 58 % en total (la interfaz gráfica se excluye porque se prueba a mano).
- Precisión con datos reales de REE (`data/demanda_ree.csv`, 20 % final como validación):

| Modelo | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---|---|---|
| Gradient Boosting | 417,1 | 559,6 | 1,36 |
| Random Forest | 461,6 | 606,9 | 1,51 |
| Regresión Lineal | 533,5 | 682,2 | 1,78 |
| Ridge Regression | 533,5 | 682,3 | 1,78 |

Solo Gradient Boosting cumple el objetivo del cliente (MAPE < 1,5 %).

**Informe automático:** cada ejecución de GitHub Actions genera el artefacto `informe-pruebas` (`informe_pruebas.html`), descargable desde la pestaña *Actions* → ejecución → *Artifacts*.

**Ronda final:** tras corregir E1 y E2 se volvieron a ejecutar todas las pruebas (local y en GitHub Actions) con resultado 39/39 superadas.

**Después de las tareas #36, #43, #47, #48 y #49** hay 58 pruebas y todas pasan (ejecución en local, 21 de diciembre).
