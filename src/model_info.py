"""Módulo de extracción y formateo de información de modelos predictivos (#36).

Pertenece a la Historia de Usuario #3 (Visualizador de modelos predictivos).
Proporciona funciones para obtener de forma estructurada las características,
hiperparámetros, métricas e importancia de variables de un modelo entrenado.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np


def get_feature_importances(
    model: Any,
    feature_names: Optional[List[str]] = None,
    top_n: Optional[int] = None,
) -> Dict[str, float]:
    """Extrae la importancia o peso de cada variable predictora si el modelo la expone.

    Soporta modelos basados en árboles (``feature_importances_``) y modelos lineales
    (valor absoluto de ``coef_``). Devuelve un diccionario ordenado de mayor a menor.
    """
    raw_scores: Optional[np.ndarray] = None
    if hasattr(model, "feature_importances_"):
        raw_scores = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw_scores = np.abs(np.asarray(model.coef_, dtype=float).ravel())

    if raw_scores is None or raw_scores.size == 0:
        return {}

    names = list(feature_names or getattr(model, "feature_names_in_", []) or [])
    if len(names) != len(raw_scores):
        names = [f"feature_{i}" for i in range(len(raw_scores))]

    total = float(np.sum(raw_scores))
    if total > 0:
        normalized = raw_scores / total
    else:
        normalized = raw_scores

    pairs = sorted(
        ((str(name), round(float(score), 4)) for name, score in zip(names, normalized)),
        key=lambda item: item[1],
        reverse=True,
    )
    if top_n is not None and top_n > 0:
        pairs = pairs[:top_n]
    return dict(pairs)


def get_model_info(
    model: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construye un diccionario completo con la información del modelo para visualización.

    Args:
        model: Estimador entrenado (debe implementar ``predict``).
        metadata: Metadatos opcionales procedentes de ``src.model_io.load_model``.

    Returns:
        Diccionario con nombre, método predictivo, descripción, paso temporal,
        variable observada, hiperparámetros, métricas y variables relevantes.

    Raises:
        ValueError: Si ``model`` es None o no implementa ``predict``.
    """
    if model is None or not callable(getattr(model, "predict", None)):
        raise ValueError("El objeto proporcionado no es un modelo predictivo válido.")

    meta = dict(metadata or {})
    method_name = type(model).__name__
    model_name = meta.get("nombre_modelo") or method_name

    params: Dict[str, Any] = {}
    if hasattr(model, "get_params"):
        try:
            params = dict(model.get_params(deep=False))
        except Exception:
            params = {}
    if not params and isinstance(meta.get("hiperparametros"), dict):
        params = dict(meta["hiperparametros"])

    feature_names = list(
        meta.get("caracteristicas")
        or getattr(model, "feature_names_in_", [])
        or []
    )
    importances = get_feature_importances(model, feature_names=feature_names, top_n=10)

    return {
        "nombre_modelo": model_name,
        "metodo_predictivo": meta.get("metodo_predictivo") or method_name,
        "descripcion": meta.get("descripcion") or f"Modelo predictivo {model_name}",
        "paso_temporal": meta.get("paso_temporal") or "No especificado",
        "variable_observada": meta.get("variable_observada") or "No especificada",
        "hiperparametros": params,
        "metricas": dict(meta.get("metricas") or {}),
        "n_caracteristicas": len(feature_names),
        "caracteristicas": [str(c) for c in feature_names],
        "importancia_variables": importances,
    }


def format_model_info_text(info: Dict[str, Any]) -> str:
    """Formatea la información estructurada del modelo en texto legible."""
    lines = [
        f"Modelo: {info.get('nombre_modelo', 'Desconocido')} ({info.get('metodo_predictivo', '-')})",
        f"Descripción: {info.get('descripcion', '-')}",
        f"Paso temporal: {info.get('paso_temporal', 'No especificado')}",
        f"Variable observada: {info.get('variable_observada', 'No especificada')}",
        f"Variables predictoras ({info.get('n_caracteristicas', 0)}): {', '.join(info.get('caracteristicas', [])) or 'N/D'}",
        "Hiperparámetros:",
    ]
    params = info.get("hiperparametros") or {}
    if params:
        for k, v in params.items():
            lines.append(f"  - {k}: {v}")
    else:
        lines.append("  - Sin hiperparámetros registrados")

    lines.append("Métricas:")
    metrics = info.get("metricas") or {}
    if metrics:
        for k, v in metrics.items():
            lines.append(f"  - {k}: {v}")
    else:
        lines.append("  - Sin métricas registradas")

    importances = info.get("importancia_variables") or {}
    if importances:
        lines.append("Importancia relativa de variables (top):")
        for k, v in importances.items():
            lines.append(f"  - {k}: {v:.4f}")

    return "\n".join(lines)
