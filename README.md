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
| Ero García Ares | Developer |
| Juan Diego Lorenzo Vázquez | Developer |
| Ander Gravato Rodelgo | Developer |
| Antón Payno Míguez | Developer |

- **Scrum Master:** pendiente de decidir (uno de los developers).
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

_Pendiente: se completará con capturas de pantalla a medida que se implementen las funcionalidades._
