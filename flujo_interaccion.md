# Flujo de interacción

Tarea #18. Aquí ponemos qué pantallas va a tener la app y en qué orden las usa el usuario.

## Pantallas

La app tiene un menú arriba con estas pantallas:

1. **Datos**: se carga el CSV, se eligen las columnas de fecha y de demanda y se ven las primeras filas. Si el CSV está mal sale un error y hay que cargar otro. (#1)
2. **Entrenar**: se elige si queremos predecir a corto o a medio plazo y qué modelos usar. Al darle a Entrenar sale una tabla con las métricas de cada modelo. Solo funciona si ya hay un CSV cargado. (#1)
3. **Visualizar**: gráfica de la demanda del CSV y gráfica de lo real contra lo que predice cada modelo. (#3 y #4)
4. **Optimizar**: se elige un modelo y el tamaño de las ventanas, y se saca el modelo optimizado y su métrica. Hace falta tener un modelo entrenado o cargado. (#5)
5. **Modelos**: guardar un modelo, cargar uno que ya teníamos guardado y reentrenarlo con un CSV nuevo. (#2 y #5)

En la Práctica 4 hicimos las pantallas 1 y 2 y la parte de guardar y cargar. Visualizar y Optimizar son de la Práctica 5.

## Diagrama

```mermaid
flowchart TD
    A([Abrir la app]) --> B[Cargar CSV]
    B --> C{CSV correcto?}
    C -- No --> E[Error] --> B
    C -- Sí --> D[Elegir columnas y ver datos]
    D --> F[Elegir plazo y modelos]
    F --> G[Entrenar]
    G --> H[Ver métricas]
    H --> I[Ver gráficas]
    H --> J[Optimizar]
    J --> K[Guardar modelo]
    A --> L[Cargar modelo guardado]
    L --> J
    L --> N[Reentrenar con CSV nuevo]
    N --> J
```

## Lo que decidimos

- **Corto plazo**: usa la demanda de las horas anteriores. **Medio plazo**: usa la de los días anteriores, hasta una semana.
- Los modelos para elegir son Regresión Lineal, Ridge, Random Forest y Gradient Boosting.
- Los datos se usan por horas. Si el CSV va cada menos tiempo, se saca la media de cada hora.

## Pantalla 4: Optimizar

Tarea #49 (historia #5). Por debajo usa `src/ventanas.py` (#47) y `src/optimizer.py` (#48).

1. Se elige un modelo entrenado o cargado y, si se quiere, un CSV más nuevo.
2. Se ponen los días de entrenamiento, validación y test.
3. Se le da a Separar y optimizar. Sale una tabla con las filas de cada incremento. Si no hay datos suficientes, sale un error y se para.
4. Al acabar se ven los mejores hiperparámetros y la métrica general, y se puede guardar el modelo.

```mermaid
flowchart TD
    A[Modelo entrenado o cargado] --> B[Elegir días de cada ventana]
    B --> C{Hay datos suficientes?}
    C -- No --> D[Mensaje de error] --> B
    C -- Sí --> E[Tabla de incrementos]
    E --> F[Buscar hiperparámetros]
    F --> G[Ver resultado]
    G --> H[Guardar modelo optimizado]
```

## Pantalla 5: Modelos (guardar, cargar y activar)

Tarea #26 (historia #2). Cómo usa el operador la pantalla de Modelos. Por debajo usa `src/model_io.py` (#27) y `src/model_lifecycle.py` (#28).

1. **Guardar**: después de entrenar, se elige uno de los modelos y se le da a Guardar. Se pone un nombre y el formato (joblib o pickle) y se guarda en la carpeta `models/` junto con sus datos: método, hiperparámetros, métricas, paso temporal y variable observada. Sale un mensaje de que se ha guardado.
2. **Cargar**: se le da a Cargar modelo y se elige un archivo `.joblib` o `.pkl` de `models/`.
   - Si el archivo está bien, sale un mensaje de que se ha cargado y se ven sus datos: descripción, paso temporal, variable observada, método con sus hiperparámetros y métricas. Lo mismo sale también por consola.
   - Si el archivo no vale o está roto, sale un mensaje de error y la app sigue funcionando normal.
3. **Activar**: con un modelo cargado, se le da a Activar y pasa a ser el modelo en explotación. En la pantalla se ve siempre cuál es el modelo activo.
4. **Reentrenar** (de momento solo por consola, con `python -m src.model_lifecycle`): con un modelo guardado, se elige un CSV nuevo y se vuelve a entrenar con el mismo método e hiperparámetros. Salen las métricas de antes y de después, y si ha mejorado se puede guardar como versión nueva y activarla.

```mermaid
flowchart TD
    A[Modelo entrenado] --> B[Guardar con nombre y formato]
    B --> C[Mensaje: modelo guardado]
    D([Pantalla Modelos]) --> E[Cargar modelo]
    E --> F{Archivo correcto?}
    F -- No --> G[Mensaje de error] --> D
    F -- Sí --> H[Confirmación y datos del modelo]
    H --> I[Activar modelo]
    I --> J[Se ve el modelo activo]
    H --> K[Elegir CSV nuevo y reentrenar]
    K --> L[Métricas antes y después]
    L --> M{Ha mejorado?}
    M -- Sí --> N[Guardar versión nueva y activar]
    M -- No --> D
```

