"""Módulo de serialización, persistencia y carga de modelos predictivos (#27).

Soporta guardado y carga de modelos entrenados de series temporales en formatos:
- ``.joblib``: recomendado para modelos de scikit-learn y grandes arrays de NumPy.
- ``.pkl`` / ``.pickle``: formato estándar de Python mediante ``pickle``.

Incluye validación de integridad, manejo de errores para archivos inválidos o
corruptos, almacenamiento de metadatos (paso temporal, variable observada,
hiperparámetros y métricas) e interfaz interactiva de carga por consola.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import pickle
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import joblib


SUPPORTED_EXTENSIONS = {".joblib", ".pkl", ".pickle"}
FORMAT_EXTENSION_MAP = {
    "joblib": ".joblib",
    "pickle": ".pkl",
}


class ModelSerializationError(ValueError):
    """Error producido al validar o serializar un modelo predictivo."""


class ModelLoadError(ValueError):
    """Error producido al cargar, validar o deserializar un archivo de modelo."""


def _is_valid_predictor(obj: Any) -> bool:
    """Comprueba si el objeto expone un método ``predict`` invocable."""
    return obj is not None and callable(getattr(obj, "predict", None))


def _extract_hyperparameters(model: Any) -> Dict[str, Any]:
    """Extrae los hiperparámetros del modelo si implementa ``get_params``."""
    get_params = getattr(model, "get_params", None)
    if callable(get_params):
        try:
            params = get_params(deep=False)
            if isinstance(params, dict):
                return dict(params)
        except TypeError:
            params = get_params()
            if isinstance(params, dict):
                return dict(params)
    return {}


def _resolve_save_path_and_format(
    filepath: Union[str, Path],
    serialization_format: Optional[str] = None,
) -> Tuple[Path, str]:
    """Resuelve la ruta de salida y el formato de serialización ('joblib' o 'pickle')."""
    path = Path(filepath)
    ext = path.suffix.lower()

    if serialization_format is not None:
        fmt = serialization_format.strip().lower()
        if fmt not in FORMAT_EXTENSION_MAP:
            raise ModelSerializationError(
                f"Formato de serialización '{serialization_format}' no soportado. "
                f"Usa 'joblib' o 'pickle'."
            )
        if not ext:
            path = path.with_suffix(FORMAT_EXTENSION_MAP[fmt])
        elif ext not in SUPPORTED_EXTENSIONS:
            raise ModelSerializationError(
                f"Extensión '{ext}' no soportada. "
                f"Extensiones válidas: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        return path, fmt

    if not ext:
        path = path.with_suffix(".joblib")
        return path, "joblib"

    if ext == ".joblib":
        return path, "joblib"
    if ext in {".pkl", ".pickle"}:
        return path, "pickle"

    raise ModelSerializationError(
        f"Extensión '{ext}' no soportada. "
        f"Extensiones válidas: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def save_model(
    model: Any,
    filepath: Union[str, Path],
    *,
    model_name: Optional[str] = None,
    description: Optional[str] = None,
    time_step: Optional[str] = None,
    target_variable: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    features: Optional[List[str]] = None,
    serialization_format: Optional[str] = None,
) -> Path:
    """Serializa un modelo predictivo entrenado junto con sus metadatos.

    Args:
        model: Objeto de modelo entrenado (debe implementar ``predict``).
        filepath: Ruta destino del archivo (``.joblib``, ``.pkl`` o ``.pickle``).
        model_name: Nombre descriptivo del modelo (ej. ``"Random Forest"``).
        description: Descripción textual del modelo.
        time_step: Paso temporal usado (ej. ``"1 hora (corto plazo)"``).
        target_variable: Variable observada (ej. ``"demanda (MW)"``).
        metrics: Diccionario con métricas de evaluación (MAE, RMSE, MAPE, etc.).
        features: Lista opcional de variables predictoras usadas en entrenamiento.
        serialization_format: Fuerza ``"joblib"`` o ``"pickle"``. Si es None,
            se infiere de la extensión del archivo (por defecto ``"joblib"``).

    Returns:
        Ruta final del archivo guardado.

    Raises:
        ModelSerializationError: Si el modelo no es válido o el formato no es soportado.
    """
    if not _is_valid_predictor(model):
        raise ModelSerializationError(
            "El objeto proporcionado no es un modelo predictivo válido (falta el método 'predict')."
        )

    target_path, fmt = _resolve_save_path_and_format(filepath, serialization_format)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    method_name = type(model).__name__
    resolved_name = model_name or method_name
    hyperparameters = _extract_hyperparameters(model)

    bundle: Dict[str, Any] = {
        "version_formato": "1.0",
        "model": model,
        "metadata": {
            "nombre_modelo": resolved_name,
            "metodo_predictivo": method_name,
            "descripcion": description or f"Modelo predictivo {resolved_name}",
            "paso_temporal": time_step or "No especificado",
            "variable_observada": target_variable or "No especificada",
            "hiperparametros": hyperparameters,
            "metricas": dict(metrics) if metrics else {},
            "caracteristicas": list(features) if features else [],
            "formato_serializacion": fmt,
            "fecha_guardado": datetime.now(timezone.utc).isoformat(),
        },
    }

    try:
        if fmt == "joblib":
            joblib.dump(bundle, target_path)
        else:
            with target_path.open("wb") as file_handle:
                pickle.dump(bundle, file_handle, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        raise ModelSerializationError(
            f"No se pudo guardar el modelo en '{target_path}': {exc}"
        ) from exc

    return target_path


def _normalize_loaded_payload(payload: Any, source_path: Path) -> Tuple[Any, Dict[str, Any]]:
    """Valida el objeto deserializado y normaliza sus metadatos."""
    if isinstance(payload, dict) and "model" in payload:
        model = payload["model"]
        raw_metadata = payload.get("metadata") or {}
        if not isinstance(raw_metadata, dict):
            raise ModelLoadError(
                f"El archivo '{source_path}' contiene metadatos con formato inválido."
            )
    elif _is_valid_predictor(payload):
        model = payload
        raw_metadata = {}
    else:
        raise ModelLoadError(
            f"El archivo '{source_path}' no contiene un modelo predictivo válido."
        )

    if not _is_valid_predictor(model):
        raise ModelLoadError(
            f"El objeto cargado desde '{source_path}' no implementa el método 'predict'."
        )

    method_name = type(model).__name__
    extracted_params = _extract_hyperparameters(model)
    stored_params = raw_metadata.get("hiperparametros")
    hyperparameters = stored_params if isinstance(stored_params, dict) and stored_params else extracted_params

    stored_metrics = raw_metadata.get("metricas")
    metrics = dict(stored_metrics) if isinstance(stored_metrics, dict) else {}

    nombre_modelo = raw_metadata.get("nombre_modelo") or method_name
    metadata: Dict[str, Any] = {
        "nombre_modelo": nombre_modelo,
        "metodo_predictivo": raw_metadata.get("metodo_predictivo") or method_name,
        "descripcion": raw_metadata.get("descripcion") or f"Modelo predictivo {nombre_modelo}",
        "paso_temporal": raw_metadata.get("paso_temporal") or "No especificado",
        "variable_observada": raw_metadata.get("variable_observada") or "No especificada",
        "hiperparametros": hyperparameters,
        "metricas": metrics,
        "caracteristicas": list(raw_metadata.get("caracteristicas") or []),
        "formato_serializacion": raw_metadata.get("formato_serializacion")
        or ("joblib" if source_path.suffix.lower() == ".joblib" else "pickle"),
        "fecha_guardado": raw_metadata.get("fecha_guardado") or "No disponible",
        "ruta_archivo": str(source_path),
    }

    return model, metadata


def load_model(filepath: Union[str, Path]) -> Tuple[Any, Dict[str, Any]]:
    """Carga un modelo predictivo desde un archivo ``.joblib`` o ``.pkl``/``.pickle``.

    Args:
        filepath: Ruta al archivo del modelo guardado.

    Returns:
        Tupla ``(model, metadata)`` con el estimador listo para predecir y sus metadatos.

    Raises:
        ModelLoadError: Si el archivo no existe, tiene extensión inválida, está vacío,
            está corrupto o no contiene un modelo válido.
    """
    path = Path(filepath)

    if not path.exists():
        raise ModelLoadError(f"El archivo '{path}' no existe.")

    if not path.is_file():
        raise ModelLoadError(f"La ruta '{path}' no corresponde a un archivo válido.")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ModelLoadError(
            f"Formato de archivo '{ext}' no soportado. "
            f"Formatos válidos: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    if path.stat().st_size == 0:
        raise ModelLoadError(f"El archivo '{path}' está vacío o corrupto.")

    try:
        if ext == ".joblib":
            payload = joblib.load(path)
        else:
            with path.open("rb") as file_handle:
                payload = pickle.load(file_handle)
    except (pickle.UnpicklingError, EOFError, ValueError, TypeError, AttributeError, ImportError, OSError) as exc:
        raise ModelLoadError(
            f"El archivo '{path}' está corrupto o no se puede deserializar: {exc}"
        ) from exc
    except Exception as exc:
        raise ModelLoadError(
            f"Error inesperado al cargar el modelo desde '{path}': {exc}"
        ) from exc

    return _normalize_loaded_payload(payload, path)


def format_model_summary(metadata: Dict[str, Any]) -> str:
    """Genera un resumen legible para consola con la información del modelo cargado."""
    lines: List[str] = [
        "=" * 60,
        "INFORMACIÓN DEL MODELO CARGADO",
        "=" * 60,
        f"Nombre / Descripción : {metadata.get('descripcion', 'No disponible')}",
        f"Paso temporal usado  : {metadata.get('paso_temporal', 'No especificado')}",
        f"Variable observada   : {metadata.get('variable_observada', 'No especificada')}",
        "-" * 60,
        f"Método predictivo    : {metadata.get('metodo_predictivo', 'Desconocido')}",
        "Hiperparámetros:",
    ]

    hyperparameters = metadata.get("hiperparametros") or {}
    if hyperparameters:
        for param, value in hyperparameters.items():
            lines.append(f"  - {param}: {value}")
    else:
        lines.append("  - No hay hiperparámetros disponibles.")

    lines.append("-" * 60)
    lines.append("Métricas del modelo:")
    metrics = metadata.get("metricas") or {}
    if metrics:
        for metric_name, metric_value in metrics.items():
            lines.append(f"  - {metric_name}: {metric_value}")
    else:
        lines.append("  - No se registraron métricas para este modelo.")

    lines.append("=" * 60)
    return "\n".join(lines)


def list_saved_models(directory: Union[str, Path] = "models") -> List[Path]:
    """Lista los archivos de modelos soportados dentro de un directorio."""
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        return []

    return sorted(
        [
            item
            for item in dir_path.iterdir()
            if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
        ],
        key=lambda p: p.name.lower(),
    )


def load_model_from_console(
    models_dir: Union[str, Path] = "models",
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Flujo interactivo de consola para seleccionar y cargar un modelo guardado.

    Muestra los modelos disponibles en ``models_dir`` (si existen), permite elegir
    uno por índice o introducir una ruta manual, valida el archivo y muestra por
    consola la confirmación junto con la información del modelo. Si el archivo es
    inválido o está corrupto, ofrece reintentar con otro archivo.

    Returns:
        Tupla ``(model, metadata)`` si la carga tuvo éxito, o ``None`` si el usuario cancela.
    """
    output_fn("\n=== Cargar Modelo ===")

    while True:
        available = list_saved_models(models_dir)
        if available:
            output_fn(f"\nModelos encontrados en '{models_dir}':")
            for idx, model_path in enumerate(available, start=1):
                output_fn(f"  [{idx}] {model_path.name}")
            prompt = (
                "\nIntroduce el número del modelo, la ruta al archivo (.pkl/.joblib) "
                "o 'salir' para cancelar: "
            )
        else:
            output_fn(f"\nNo se encontraron modelos guardados en '{models_dir}'.")
            prompt = "\nIntroduce la ruta al archivo del modelo (.pkl/.joblib) o 'salir' para cancelar: "

        selection = input_fn(prompt).strip()
        if not selection:
            output_fn("Error: No se ha introducido ninguna ruta o selección.")
            retry = input_fn("¿Deseas intentar cargar otro archivo? (s/n): ").strip().lower()
            if retry not in {"s", "si", "sí", "y", "yes"}:
                return None
            continue

        if selection.lower() in {"salir", "exit", "q", "cancelar"}:
            output_fn("Operación de carga cancelada por el usuario.")
            return None

        if available and selection.isdigit():
            index = int(selection) - 1
            if 0 <= index < len(available):
                selected_path: Union[str, Path] = available[index]
            else:
                output_fn(
                    f"Error: Selección fuera de rango. Elige un número entre 1 y {len(available)}."
                )
                retry = input_fn("¿Deseas intentar cargar otro archivo? (s/n): ").strip().lower()
                if retry not in {"s", "si", "sí", "y", "yes"}:
                    return None
                continue
        else:
            selected_path = selection

        try:
            model, metadata = load_model(selected_path)
        except ModelLoadError as exc:
            output_fn(f"\n[ERROR] No se pudo cargar el modelo: {exc}")
            retry = input_fn("¿Deseas intentar cargar otro archivo? (s/n): ").strip().lower()
            if retry not in {"s", "si", "sí", "y", "yes"}:
                return None
            continue

        output_fn(
            f"\n[OK] El modelo '{metadata['nombre_modelo']}' ha sido recuperado exitosamente "
            f"desde '{selected_path}'."
        )
        output_fn(format_model_summary(metadata))
        return model, metadata


if __name__ == "__main__":
    load_model_from_console()
