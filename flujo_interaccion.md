# Flujo de interacción

Tarea #18. Aquí ponemos qué pantallas va a tener la app y en qué orden las usa el usuario.

## Pantallas

La app tiene un menú a la izquierda con estas pantallas:

1. **Datos**: se carga el CSV y se ven las primeras filas. Si el CSV está mal sale un error y hay que cargar otro. (#1)
2. **Entrenar**: se elige si queremos predecir a corto o a medio plazo y qué modelos usar. Al darle a Entrenar sale una tabla con las métricas de cada modelo. Solo funciona si ya hay un CSV cargado. (#1)
3. **Visualizar**: gráfica de la demanda del CSV y gráfica de lo real contra lo que predice cada modelo. (#3 y #4)
4. **Optimizar**: con los modelos ya entrenados se saca el modelo optimizado y su métrica. Hace falta haber entrenado antes. (#5)
5. **Modelos**: guardar un modelo, cargar uno que ya teníamos guardado y reentrenarlo con un CSV nuevo. (#2 y #5)

En este sprint hacemos las pantallas 1 y 2 y la parte de guardar y cargar. El resto va en el siguiente.

## Diagrama

```mermaid
flowchart TD
    A([Abrir la app]) --> B[Cargar CSV]
    B --> C{CSV correcto?}
    C -- No --> E[Error] --> B
    C -- Sí --> D[Ver datos]
    D --> F[Elegir plazo y modelos]
    F --> G[Entrenar]
    G --> H[Ver métricas]
    H --> I[Ver gráficas]
    H --> J[Optimizar]
    J --> K[Guardar modelo]
    A --> L[Cargar modelo guardado]
    L --> N[Reentrenar con CSV nuevo]
    N --> J
```

## Falta por decidir

- Cuánto es corto y medio plazo (horas, días...). Lo vemos cuando tengamos el dataset.
- Qué modelos salen para elegir (tarea #21).
