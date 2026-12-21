# SCRUM-GRUPOJ

![CI - Tests con pytest](https://github.com/erocho33/SCRUM-GRUPOJ/actions/workflows/ci.yml/badge.svg)

Práctica de **Desarrollo ágil con Scrum** de Ingeniería de Software (2º Grado en Inteligencia Artificial, USC), curso 2026-2027. Grupo J.

## Descripción del proyecto

Aplicación en Python con interfaz gráfica para la predicción de **demanda eléctrica** y de **generación de energía renovable**, dentro del proyecto para Red Eléctrica de España (REE).

La aplicación permite:

- Cargar datos de series temporales desde archivos de texto (CSV).
- Crear, entrenar y validar modelos de predicción de series temporales.
- Visualizar los modelos y sus resultados.
- Obtener la métrica general de un modelo optimizado a partir de los modelos entrenados y validados.
- Guardar y cargar modelos.
- Reentrenar los modelos con datos nuevos para obtener un nuevo modelo optimizado.

> Estado: en desarrollo.

## Equipo

| Integrante | Rol |
|---|---|
| Ero García Ares | Developer y Scrum Master |
| Juan Diego Lorenzo Vázquez | Developer |
| Ander Gravato Rodelgo | Developer |
| Antón Payno Míguez | Developer |

- **Product Owner:** el profesor de la asignatura.

## Herramientas

- **Lenguaje:** Python
- **Gestión del proyecto (Scrum):** Taiga
- **Control de versiones:** Git + GitHub
- **Pruebas automatizadas:** Pytest + pytest-cov
- **Integración continua:** GitHub Actions

## Guía de instalación

Requisitos: Python 3.12 o superior.

```bash
git clone https://github.com/erocho33/SCRUM-GRUPOJ.git
cd SCRUM-GRUPOJ
python -m venv .venv
# Windows: .venv\Scripts\activate   ·   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Para arrancar la interfaz gráfica:

```bash
python -m src.gui
```

## Pruebas

Las pruebas están en la carpeta `tests/` y se ejecutan con Pytest:

```bash
pip install pytest pytest-cov
pytest -v --cov=src --cov-report=term-missing
```

| Archivo de pruebas | Qué comprueba |
|---|---|
| `test_data_loader.py` | Carga y limpieza del CSV (separadores, duplicados, huecos, columnas que faltan) y división train/test respetando el orden temporal |
| `test_features.py` | Variables de calendario, rezagos y medias móviles sin fuga de datos, horizontes corto y medio |
| `test_models.py` | Métricas (MAE, RMSE, MAPE), entrenamiento de varios modelos y errores con modelos no válidos |
| `test_model_io.py` | Guardar y cargar modelos en `.joblib` y `.pkl`, y errores con archivos vacíos, corruptos o inexistentes |
| `test_model_lifecycle.py` | Activar, sustituir y desactivar el modelo en explotación, con su historial |
| `test_model_info.py` | Información del modelo: hiperparámetros, métricas y variables que usa |
| `test_forecast.py` | Curva de demanda prevista junto a la real y la programada, y cambio de granularidad |
| `test_ventanas.py` | Separación de los datos en ventanas incrementales por días |
| `test_optimizer.py` | Búsqueda de los mejores hiperparámetros de cada modelo |
| `test_optimizar_ventanas.py` | Optimización usando las ventanas por días, como en la pantalla Optimizar |
| `test_flujo_usuario.py` | Pruebas funcionales del flujo completo del usuario: cargar CSV, entrenar, guardar, cargar, predecir y reentrenar, con datos reales de REE y casos de error |

La interfaz gráfica (`src/gui.py`) se excluye de la cobertura porque se prueba manualmente.

El plan de pruebas completo (casos automáticos, pruebas manuales de la interfaz, fallos detectados e informe de resultados) está en [`docs/PLAN_DE_PRUEBAS.md`](docs/PLAN_DE_PRUEBAS.md).

## Integración continua

Cada `push` a `main` o `develop` y cada Pull Request que modifique `src/`, `tests/`, `requirements.txt` o el workflow lanza el workflow `.github/workflows/ci.yml` en GitHub Actions:

1. Descarga el código.
2. Instala Python 3.12 y las dependencias de `requirements.txt`.
3. Compila el código (`python -m compileall src`) para detectar errores de sintaxis.
4. Ejecuta todas las pruebas con Pytest y muestra la cobertura.
5. Guarda un informe HTML de las pruebas como artefacto (`informe-pruebas`), descargable desde la ejecución.

También se puede lanzar a mano desde *Actions* → *CI - Tests con pytest* → *Run workflow*.

Si alguna prueba falla, la ejecución aparece en rojo en la pestaña *Actions* y en el Pull Request, y no se debe fusionar hasta corregirla.

## Manual de usuario

La aplicación se abre con `python -m src.gui` desde la carpeta del proyecto (ver [Guía de instalación](#guía-de-instalación)). Arriba hay una barra con las cinco pantallas, que se usan en orden: primero se cargan los datos, después se entrenan los modelos, luego se pueden optimizar y por último se guardan, se cargan y se activan.

![Pantalla inicial de la aplicación](docs/img/01_inicio.png)

> La pantalla **4. Optimizar** está desactivada hasta que haya un modelo entrenado o cargado. La pantalla **3. Visualizar** todavía no está disponible.

### 1. Cargar los datos

1. Pulsa **Cargar CSV** y elige un archivo de demanda. En la carpeta `data/` está `demanda_ree.csv`, con 4382 registros horarios descargados de REE.
2. Si el archivo es válido, al lado del botón aparece *✔ Archivo válido* con el número de registros, y abajo se muestran las primeras 15 filas.
3. En **Selección de columnas** elige cuál es la columna de fecha (entrada) y cuál la de demanda (salida), y pulsa **Aplicar columnas**. Si el archivo tiene `fecha` y `demanda`, ya salen elegidas.
4. Pulsa **Ir a Entrenar →** para pasar a la siguiente pantalla.

![CSV cargado correctamente con la vista previa](docs/img/03_csv_cargado.png)

El CSV tiene que tener una columna con la fecha y la hora y otra con la demanda en MW, y pueden llamarse de cualquier manera. Puede estar separado por comas o por punto y coma. Al cargarlo, la aplicación ordena las filas por fecha, elimina las fechas repetidas y rellena los valores de demanda que falten.

También se pueden cargar los datasets del cliente (`Dataset_Prevision_Demanda.csv` y `Dataset_Optimizacion_Demanda.csv`), que tienen las columnas `Hora` y `Real`. Como van cada 5 minutos, para entrenar se calcula la media de cada hora.

Si el archivo no tiene una fecha y una demanda o no es un CSV, aparece *✖ CSV inválido* y una ventana que explica el error. La aplicación sigue funcionando y se puede cargar otro archivo.

![Error al cargar un CSV sin las columnas fecha y demanda](docs/img/02_csv_invalido.png)

### 2. Entrenar los modelos

1. Elige el **horizonte de predicción**:
   - **Corto plazo**: usa la demanda de las horas anteriores (1, 2, 3 y 24 horas antes) y medias de las últimas 3, 6 y 24 horas.
   - **Medio plazo**: usa la demanda de días anteriores (1, 2, 3 y 7 días antes) y medias de 1, 3 y 7 días.
2. Marca los **modelos** que quieras entrenar: Regresión Lineal, Ridge Regression, Random Forest y Gradient Boosting.
3. Pulsa **Entrenar**. La aplicación usa el 80 % primero de los datos para entrenar y el 20 % final para comprobar cómo predice cada modelo.
4. Al terminar aparece un mensaje con el mejor modelo, y la tabla **Métricas en el conjunto de test** muestra el error de cada uno, de mejor a peor.

![Modelos entrenados con sus métricas](docs/img/05_entrenar_metricas.png)

Las métricas son:

| Métrica | Qué significa |
|---|---|
| MAE | Error medio en MW entre la demanda real y la predicha |
| RMSE | Como el MAE, pero penaliza más los errores grandes |
| MAPE (%) | Error medio en porcentaje. El objetivo del cliente es que sea menor del 1,5 % |

El botón **Entrenar** está desactivado mientras no haya un CSV válido cargado, y si no se marca ningún modelo aparece un aviso.

### 4. Optimizar un modelo

Esta pantalla busca los hiperparámetros que mejor funcionan para un modelo. Se activa sola cuando hay un modelo entrenado o cargado.

1. Elige el **modelo**. Se usan los datos que ya están cargados, o puedes pulsar **Cargar CSV actualizado** para usar otros más nuevos.
2. Escribe los **días** de cada ventana: entrenamiento, validación y test. Por defecto son 30, 7 y 7.
3. Pulsa **Separar y optimizar**. Los datos se dividen en incrementos, siempre en orden de fechas, y la tabla muestra cuántas filas tiene cada uno.
4. Al terminar se ven el horizonte, la variable observada, el método, los mejores hiperparámetros y la métrica general.
5. Pulsa **Guardar modelo optimizado** para guardarlo en un archivo. Después se puede cargar desde la pantalla **5. Modelos**.

![Modelo optimizado con sus ventanas y métricas](docs/img/07_optimizar.png)

En cada incremento crece la ventana de entrenamiento, y justo después van la de validación y la de test. Con la validación se eligen los hiperparámetros, y con el test se calcula la métrica general.

Si no hay datos suficientes para un incremento, sale un mensaje que dice cuántos días hacen falta. Con `demanda_ree.csv` tarda menos de un minuto, pero con `Dataset_Optimizacion_Demanda.csv` puede tardar varios.

### 5. Guardar, cargar y activar modelos

**Guardar un modelo entrenado**

1. En **Modelo entrenado**, elige uno de los modelos que acabas de entrenar.
2. Escribe un **nombre de archivo** y elige el **formato** (`joblib` o `pickle`).
3. Pulsa **Guardar modelo**. El modelo se guarda en la carpeta `models/` junto con sus datos: método, hiperparámetros, métricas, horizonte y variable observada.

El botón **Crear modelo de prueba** crea un modelo sencillo para probar esta pantalla sin tener que entrenar antes.

![Pantalla de gestión de modelos](docs/img/06_modelos.png)

**Cargar un modelo guardado**

1. Pulsa **Cargar modelo…** y elige un archivo `.joblib` o `.pkl` de la carpeta `models/`.
2. Abajo se muestra la información del modelo: descripción, horizonte, variable observada, método con sus hiperparámetros y métricas. La misma información sale también por la consola.

Si el archivo no es un modelo válido (por ejemplo, un `.csv` o un archivo dañado), aparece un mensaje de error y la aplicación sigue funcionando.

![Información de un modelo cargado](docs/img/08_modelo_cargado.png)

**Activar un modelo**

Con un modelo cargado, pulsa **Activar modelo cargado**. El recuadro de arriba, **Modelo activo en explotación**, pasa a mostrar ese modelo. El modelo activo se recuerda aunque se cierre la aplicación (se guarda en `state/active_model.json`).

![Modelo activado como modelo en explotación](docs/img/09_modelo_activo.png)

### Reentrenar un modelo con datos nuevos

En esta versión el reentrenamiento se hace desde la consola:

```bash
python -m src.model_lifecycle
```

El menú permite ver el modelo activo (opción 1), activar un modelo guardado (opción 2) y reentrenar un modelo con un CSV nuevo (opción 3). Al reentrenar se muestran las métricas de antes y de después, y se puede guardar la nueva versión y activarla.

### Limitaciones de esta versión

- La pantalla **Visualizar** (gráficas de demanda real frente a la predicha) todavía no está disponible.
- Los modelos trabajan por horas. Si los datos van cada menos tiempo, se usa la media de cada hora.
- El reentrenamiento solo está disponible desde la consola.

