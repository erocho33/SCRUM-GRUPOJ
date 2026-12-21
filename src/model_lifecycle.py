"""Módulo de activación de modelos y reentrenamiento con nuevos archivos CSV (#28).

Proporciona el ciclo de vida posterior a la carga de un modelo predictivo:
1. Activación del modelo en explotación y persistencia de su estado en ``state/``.
2. Reentrenamiento de un modelo existente (clonando su método e hiperparámetros)
   a partir de un nuevo archivo CSV de series temporales.
3. Evaluación comparativa de métricas antes y después del reentrenamiento,
   guardado de la nueva versión y promoción opcional a modelo activo.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data_loader import load_demand_csv, split_train_test
from src.features import build_features
from src.models import compute_metrics

try:
    from src import model_io as _model_io
except ImportError:
    _model_io = None


SUPPORTED_MODEL_EXTENSIONS = {".joblib", ".pkl", ".pickle"}
DEFAULT_STATE_FILE = Path("state/active_model.json")
DATE_COLUMN_CANDIDATES = ("fecha", "hora", "fecha_hora", "datetime", "timestamp", "date", "time")
TARGET_COLUMN_CANDIDATES = ("demanda", "real", "demanda_real", "target", "valor", "consumo", "generacion")


class ModelActivationError(ValueError):
    """Error producido al activar, consultar o desactivar el modelo en explotación."""


class ModelRetrainingError(ValueError):
    """Error producido durante el reentrenamiento de un modelo con un nuevo CSV."""


def _is_valid_predictor(obj: Any) -> bool:
    """Comprueba si el objeto expone un método ``predict`` invocable."""
    return obj is not None and callable(getattr(obj, "predict", None))


def _load_model_compatible(filepath: Union[str, Path]) -> Tuple[Any, Dict[str, Any]]:
    """Carga un modelo usando ``src.model_io`` si está disponible, o un lector compatible."""
    if _model_io is not None and callable(getattr(_model_io, "load_model", None)):
        return _model_io.load_model(filepath)

    path = Path(filepath)
    if not path.exists() or not path.is_file():
        raise ModelActivationError(f"El archivo de modelo '{path}' no existe.")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_MODEL_EXTENSIONS:
        raise ModelActivationError(
            f"Extensión '{ext}' no soportada. Usa: {sorted(SUPPORTED_MODEL_EXTENSIONS)}"
        )

    if path.stat().st_size == 0:
        raise ModelActivationError(f"El archivo de modelo '{path}' está vacío.")

    try:
        if ext == ".joblib":
            payload = joblib.load(path)
        else:
            with path.open("rb") as fh:
                payload = pickle.load(fh)
    except Exception as exc:
        raise ModelActivationError(f"No se pudo deserializar '{path}': {exc}") from exc

    if isinstance(payload, dict) and "model" in payload:
        model = payload["model"]
        metadata = dict(payload.get("metadata") or {})
    else:
        model = payload
        metadata = {}

    if not _is_valid_predictor(model):
        raise ModelActivationError(
            f"El archivo '{path}' no contiene un modelo predictivo válido."
        )

    method_name = type(model).__name__
    params = model.get_params(deep=False) if hasattr(model, "get_params") else {}
    metadata.setdefault("nombre_modelo", method_name)
    metadata.setdefault("metodo_predictivo", method_name)
    metadata.setdefault("descripcion", f"Modelo predictivo {metadata['nombre_modelo']}")
    metadata.setdefault("paso_temporal", "No especificado")
    metadata.setdefault("variable_observada", "No especificada")
    metadata.setdefault("hiperparametros", params)
    metadata.setdefault("metricas", {})
    metadata.setdefault("caracteristicas", [])
    metadata["ruta_archivo"] = str(path)
    return model, metadata


def _save_model_compatible(
    model: Any,
    filepath: Union[str, Path],
    metadata: Dict[str, Any],
) -> Path:
    """Guarda un modelo usando ``src.model_io.save_model`` si está disponible, o el formato estándar."""
    if _model_io is not None and callable(getattr(_model_io, "save_model", None)):
        return _model_io.save_model(
            model,
            filepath,
            model_name=metadata.get("nombre_modelo"),
            description=metadata.get("descripcion"),
            time_step=metadata.get("paso_temporal"),
            target_variable=metadata.get("variable_observada"),
            metrics=metadata.get("metricas"),
            features=metadata.get("caracteristicas"),
        )

    path = Path(filepath)
    if not path.suffix:
        path = path.with_suffix(".joblib")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_MODEL_EXTENSIONS:
        raise ModelRetrainingError(
            f"Extensión '{ext}' no soportada para guardar el modelo."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "version_formato": "1.0",
        "model": model,
        "metadata": metadata,
    }
    if ext == ".joblib":
        joblib.dump(bundle, path)
    else:
        with path.open("wb") as fh:
            pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def _json_safe(value: Any) -> Any:
    """Convierte valores NumPy/Path a tipos serializables en JSON."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def activate_model(
    model_path: Union[str, Path],
    state_file: Union[str, Path] = DEFAULT_STATE_FILE,
    *,
    metadata_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Activa un modelo guardado como modelo en explotación y persiste su estado.

    Args:
        model_path: Ruta al archivo ``.joblib`` o ``.pkl`` del modelo a activar.
        state_file: Ruta del archivo JSON donde se registra el modelo activo.
        metadata_override: Metadatos adicionales a combinar en el registro de estado.

    Returns:
        Diccionario con la información del modelo activado.

    Raises:
        ModelActivationError: Si el archivo del modelo no existe o es inválido.
    """
    resolved_model_path = Path(model_path)
    try:
        model, loaded_metadata = _load_model_compatible(resolved_model_path)
    except Exception as exc:
        raise ModelActivationError(
            f"No se pudo activar el modelo '{resolved_model_path}': {exc}"
        ) from exc

    if not hasattr(model, "fit"):
        # Un modelo activo puede solo predecir; no exigimos fit aquí, solo predict.
        pass

    merged_metadata = dict(loaded_metadata)
    if metadata_override:
        merged_metadata.update(metadata_override)

    state_path = Path(state_file)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    previous_history: List[Dict[str, Any]] = []
    if state_path.exists():
        try:
            existing = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("history"), list):
                previous_history = existing["history"][-9:]
            if isinstance(existing, dict) and existing.get("active_model_path"):
                previous_history.append(
                    {
                        "model_path": existing.get("active_model_path"),
                        "nombre_modelo": existing.get("nombre_modelo"),
                        "activated_at": existing.get("activated_at"),
                        "metricas": existing.get("metricas", {}),
                    }
                )
        except Exception:
            previous_history = []

    activation_record: Dict[str, Any] = {
        "active_model_path": str(resolved_model_path),
        "activated_at": datetime.now(timezone.utc).isoformat(),
        "nombre_modelo": merged_metadata.get("nombre_modelo", type(model).__name__),
        "metodo_predictivo": merged_metadata.get("metodo_predictivo", type(model).__name__),
        "descripcion": merged_metadata.get("descripcion", ""),
        "paso_temporal": merged_metadata.get("paso_temporal", "No especificado"),
        "variable_observada": merged_metadata.get("variable_observada", "No especificada"),
        "hiperparametros": _json_safe(merged_metadata.get("hiperparametros", {})),
        "metricas": _json_safe(merged_metadata.get("metricas", {})),
        "caracteristicas": _json_safe(merged_metadata.get("caracteristicas", [])),
        "history": _json_safe(previous_history),
    }

    state_path.write_text(
        json.dumps(activation_record, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return activation_record


def get_active_model_info(
    state_file: Union[str, Path] = DEFAULT_STATE_FILE,
) -> Optional[Dict[str, Any]]:
    """Devuelve el registro JSON del modelo activo o ``None`` si no hay ninguno."""
    state_path = Path(state_file)
    if not state_path.exists() or state_path.stat().st_size == 0:
        return None

    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelActivationError(
            f"El archivo de estado '{state_path}' está corrupto: {exc}"
        ) from exc

    if not isinstance(data, dict) or not data.get("active_model_path"):
        return None
    return data


def get_active_model(
    state_file: Union[str, Path] = DEFAULT_STATE_FILE,
) -> Tuple[Any, Dict[str, Any]]:
    """Carga y devuelve el modelo actualmente activo junto con sus metadatos.

    Raises:
        ModelActivationError: Si no hay ningún modelo activo o su archivo no es válido.
    """
    info = get_active_model_info(state_file)
    if info is None:
        raise ModelActivationError(
            "No hay ningún modelo activo registrado. Activa un modelo primero."
        )

    model_path = Path(info["active_model_path"])
    try:
        model, metadata = _load_model_compatible(model_path)
    except Exception as exc:
        raise ModelActivationError(
            f"No se pudo cargar el modelo activo desde '{model_path}': {exc}"
        ) from exc

    metadata["activated_at"] = info.get("activated_at")
    return model, metadata


def deactivate_model(state_file: Union[str, Path] = DEFAULT_STATE_FILE) -> bool:
    """Elimina el registro de modelo activo. Devuelve True si existía alguno."""
    state_path = Path(state_file)
    if state_path.exists():
        state_path.unlink()
        return True
    return False


def _detect_csv_columns(
    csv_source: Union[str, Path],
    date_col: Optional[str] = None,
    target_col: Optional[str] = None,
) -> Tuple[str, str]:
    """Detecta automáticamente las columnas de fecha y variable objetivo de un CSV."""
    header_df = pd.read_csv(csv_source, sep=None, engine="python", nrows=0)
    normalized_cols = [col.strip().lower() for col in header_df.columns]

    resolved_date = date_col.strip().lower() if date_col else None
    if not resolved_date or resolved_date not in normalized_cols:
        resolved_date = next(
            (candidate for candidate in DATE_COLUMN_CANDIDATES if candidate in normalized_cols),
            None,
        )

    resolved_target = target_col.strip().lower() if target_col else None
    if not resolved_target or resolved_target not in normalized_cols:
        resolved_target = next(
            (candidate for candidate in TARGET_COLUMN_CANDIDATES if candidate in normalized_cols),
            None,
        )

    if not resolved_date or not resolved_target:
        raise ModelRetrainingError(
            f"No se pudieron identificar las columnas temporal y objetivo en '{csv_source}'. "
            f"Columnas detectadas: {normalized_cols}"
        )

    return resolved_date, resolved_target


def _infer_horizon(metadata: Dict[str, Any], explicit_horizon: Optional[str]) -> str:
    """Infiere el horizonte ('corto' o 'medio') a partir de parámetro o metadatos."""
    if explicit_horizon:
        normalized = explicit_horizon.strip().lower()
        return "medio" if "medio" in normalized else "corto"

    paso = str(metadata.get("paso_temporal", "")).lower()
    if "medio" in paso or "semanal" in paso:
        return "medio"
    return "corto"


def _clone_estimator(model: Any) -> Any:
    """Clona un estimador conservando su clase e hiperparámetros."""
    try:
        return clone(model)
    except Exception:
        if hasattr(model, "get_params"):
            try:
                return type(model)(**model.get_params(deep=False))
            except Exception:
                pass
        return deepcopy(model)


def _select_feature_columns(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    base_model: Any,
    metadata: Dict[str, Any],
    date_col: str,
    target_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Alinea las columnas predictoras con las esperadas por el modelo base si están disponibles."""
    # feature_names_in_ es un array de NumPy: no se puede usar con "or" (error de valor de verdad ambiguo)
    expected_features = list(getattr(base_model, "feature_names_in_", []))
    if not expected_features:
        expected_features = list(metadata.get("caracteristicas") or [])
    if expected_features and all(col in X_train.columns for col in expected_features):
        return X_train[expected_features], X_test[expected_features], expected_features

    # Si no coinciden exactamente (p. ej. CSV con columnas extra como 'prevista'/'programada'),
    # nos quedamos con las columnas numéricas generadas por build_features excluyendo auxiliares no esperadas.
    numeric_cols = [
        col
        for col in X_train.columns
        if col not in (date_col, target_col) and pd.api.types.is_numeric_dtype(X_train[col])
    ]
    if not numeric_cols:
        raise ModelRetrainingError("No hay columnas numéricas válidas para reentrenar el modelo.")
    return X_train[numeric_cols], X_test[numeric_cols], numeric_cols


def _has_improved(
    previous_metrics: Dict[str, Any],
    new_metrics: Dict[str, float],
    primary_metric: str = "MAPE (%)",
) -> Optional[bool]:
    """Compara si la métrica principal ha mejorado (menor error es mejor)."""
    if not previous_metrics:
        return None

    for candidate in (primary_metric, "RMSE", "MAE"):
        prev_val = previous_metrics.get(candidate)
        new_val = new_metrics.get(candidate)
        if isinstance(prev_val, (int, float)) and isinstance(new_val, (int, float)):
            if not (np.isnan(prev_val) or np.isnan(new_val)):
                return bool(new_val <= prev_val)
    return None


def retrain_model_from_csv(
    csv_path: Union[str, Path],
    *,
    model_path: Optional[Union[str, Path]] = None,
    state_file: Union[str, Path] = DEFAULT_STATE_FILE,
    date_col: Optional[str] = None,
    target_col: Optional[str] = None,
    horizon: Optional[str] = None,
    test_ratio: float = 0.2,
    output_path: Optional[Union[str, Path]] = None,
    activate_after_retrain: bool = False,
    activate_only_if_improved: bool = False,
) -> Dict[str, Any]:
    """Reentrena un modelo guardado (o el modelo activo) usando un nuevo archivo CSV.

    Args:
        csv_path: Ruta al nuevo CSV de serie temporal.
        model_path: Ruta al modelo base guardado. Si es None, usa el modelo activo.
        state_file: Archivo de estado del modelo activo.
        date_col: Columna de fecha/hora (se autodetecta si es None).
        target_col: Columna objetivo (se autodetecta si es None).
        horizon: Horizonte temporal ('corto' o 'medio'). Si es None, se infiere.
        test_ratio: Proporción de datos finales reservada para validar el reentrenamiento.
        output_path: Ruta donde guardar el modelo reentrenado. Si es None y
            ``activate_after_retrain`` es True, se guarda automáticamente en ``models/``.
        activate_after_retrain: Si es True, activa el modelo reentrenado tras guardarlo.
        activate_only_if_improved: Si es True junto con ``activate_after_retrain``,
            solo lo activa si sus métricas igualan o mejoran las anteriores.

    Returns:
        Diccionario con ``retrained_model``, ``metadata``, ``previous_metrics``,
        ``new_metrics``, ``improved``, ``saved_path`` y ``activated``.

    Raises:
        ModelRetrainingError: Si falla la carga del modelo, la lectura del CSV o el ajuste.
    """
    csv_file = Path(csv_path)
    if not csv_file.exists() or not csv_file.is_file():
        raise ModelRetrainingError(f"El archivo CSV '{csv_file}' no existe.")

    try:
        if model_path is not None:
            base_model, base_metadata = _load_model_compatible(model_path)
            source_model_path = Path(model_path)
        else:
            base_model, base_metadata = get_active_model(state_file)
            source_model_path = Path(base_metadata["ruta_archivo"])
    except Exception as exc:
        raise ModelRetrainingError(f"No se pudo obtener el modelo base para reentrenar: {exc}") from exc

    if not callable(getattr(base_model, "fit", None)):
        raise ModelRetrainingError(
            f"El modelo '{type(base_model).__name__}' no soporta reentrenamiento (.fit)."
        )

    try:
        resolved_date, resolved_target = _detect_csv_columns(
            csv_file, date_col=date_col, target_col=target_col
        )
        df_clean = load_demand_csv(
            csv_file,
            date_col=resolved_date,
            target_col=resolved_target,
        )
        # Evita colisión con la columna de característica 'hora' generada por add_calendar_features
        feature_date_col = resolved_date
        if resolved_date == "hora" and "fecha" not in df_clean.columns:
            df_clean = df_clean.rename(columns={"hora": "fecha"})
            feature_date_col = "fecha"

        resolved_horizon = _infer_horizon(base_metadata, horizon)
        df_features = build_features(
            df_clean,
            date_col=feature_date_col,
            target_col=resolved_target,
            horizon=resolved_horizon,
        )
        if len(df_features) < 20:
            raise ModelRetrainingError(
                f"El CSV '{csv_file}' no tiene suficientes registros tras generar características "
                f"({len(df_features)} filas)."
            )
        X_train, X_test, y_train, y_test, _ = split_train_test(
            df_features,
            date_col=feature_date_col,
            target_col=resolved_target,
            test_ratio=test_ratio,
        )
        X_train, X_test, used_features = _select_feature_columns(
            X_train, X_test, base_model, base_metadata, feature_date_col, resolved_target
        )
    except ModelRetrainingError:
        raise
    except Exception as exc:
        raise ModelRetrainingError(
            f"Error al preparar los datos de '{csv_file}' para reentrenamiento: {exc}"
        ) from exc

    retrained_model = _clone_estimator(base_model)
    try:
        retrained_model.fit(X_train, y_train)
        y_pred = retrained_model.predict(X_test)
        new_metrics = compute_metrics(y_test, y_pred)
    except Exception as exc:
        raise ModelRetrainingError(f"Error al ajustar el modelo con los nuevos datos: {exc}") from exc

    previous_metrics = dict(base_metadata.get("metricas") or {})
    improved = _has_improved(previous_metrics, new_metrics)

    updated_metadata: Dict[str, Any] = dict(base_metadata)
    updated_metadata.update(
        {
            "metodo_predictivo": type(retrained_model).__name__,
            "paso_temporal": base_metadata.get("paso_temporal")
            if base_metadata.get("paso_temporal") not in (None, "", "No especificado")
            else f"{resolved_horizon} plazo",
            "variable_observada": resolved_target
            if base_metadata.get("variable_observada") in (None, "", "No especificada")
            else base_metadata.get("variable_observada"),
            "hiperparametros": retrained_model.get_params(deep=False)
            if hasattr(retrained_model, "get_params")
            else base_metadata.get("hiperparametros", {}),
            "metricas": new_metrics,
            "metricas_anteriores": previous_metrics,
            "caracteristicas": used_features,
            "dataset_reentrenamiento": str(csv_file),
            "registros_entrenamiento": int(len(X_train)),
            "registros_validacion": int(len(X_test)),
            "modelo_origen": str(source_model_path),
            "fecha_reentrenamiento": datetime.now(timezone.utc).isoformat(),
        }
    )

    saved_path: Optional[Path] = None
    if output_path is not None:
        saved_path = _save_model_compatible(retrained_model, output_path, updated_metadata)
    elif activate_after_retrain:
        timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        auto_name = f"{source_model_path.stem}_reentrenado_{timestamp_tag}.joblib"
        saved_path = _save_model_compatible(
            retrained_model,
            Path("models") / auto_name,
            updated_metadata,
        )

    activated = False
    if activate_after_retrain and saved_path is not None:
        should_activate = True if not activate_only_if_improved else (improved is not False)
        if should_activate:
            activate_model(saved_path, state_file=state_file, metadata_override=updated_metadata)
            activated = True

    return {
        "retrained_model": retrained_model,
        "metadata": updated_metadata,
        "previous_metrics": previous_metrics,
        "new_metrics": new_metrics,
        "improved": improved,
        "saved_path": saved_path,
        "activated": activated,
    }


def list_csv_datasets(directory: Union[str, Path] = "data") -> List[Path]:
    """Lista los archivos ``.csv`` disponibles en el directorio de datos."""
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        return []
    return sorted(
        [p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() == ".csv"],
        key=lambda p: p.name.lower(),
    )


def run_lifecycle_console(
    models_dir: Union[str, Path] = "models",
    data_dir: Union[str, Path] = "data",
    state_file: Union[str, Path] = DEFAULT_STATE_FILE,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """Menú de consola para consultar/activar modelos y reentrenar con nuevos CSV."""
    while True:
        output_fn("\n=== Activación y Reentrenamiento de Modelos ===")
        output_fn("  [1] Ver modelo activo actual")
        output_fn("  [2] Activar un modelo guardado")
        output_fn("  [3] Reentrenar modelo con un nuevo CSV")
        output_fn("  [0] Salir")

        option = input_fn("\nSelecciona una opción: ").strip()
        if option == "0":
            output_fn("Saliendo del gestor de activación y reentrenamiento.")
            return

        if option == "1":
            try:
                info = get_active_model_info(state_file)
            except ModelActivationError as exc:
                output_fn(f"[ERROR] {exc}")
                continue

            if not info:
                output_fn("No hay ningún modelo activo actualmente.")
            else:
                output_fn(
                    f"\nModelo activo: {info['nombre_modelo']} ({info['metodo_predictivo']})\n"
                    f"Ruta         : {info['active_model_path']}\n"
                    f"Activado el  : {info['activated_at']}\n"
                    f"Métricas     : {info.get('metricas', {})}"
                )

        elif option == "2":
            model_path = input_fn(
                f"Introduce la ruta al modelo a activar (ej. {models_dir}/modelo.joblib): "
            ).strip()
            try:
                record = activate_model(model_path, state_file=state_file)
                output_fn(
                    f"[OK] Modelo '{record['nombre_modelo']}' activado desde '{record['active_model_path']}'."
                )
            except ModelActivationError as exc:
                output_fn(f"[ERROR] {exc}")

        elif option == "3":
            csvs = list_csv_datasets(data_dir)
            if csvs:
                output_fn(f"\nDatasets CSV encontrados en '{data_dir}':")
                for idx, csv_p in enumerate(csvs, start=1):
                    output_fn(f"  [{idx}] {csv_p.name}")
            csv_choice = input_fn(
                "Elige número del CSV o escribe la ruta al archivo CSV: "
            ).strip()
            if csvs and csv_choice.isdigit():
                idx = int(csv_choice) - 1
                if not 0 <= idx < len(csvs):
                    output_fn("[ERROR] Número de CSV fuera de rango.")
                    continue
                csv_path: Union[str, Path] = csvs[idx]
            else:
                csv_path = csv_choice

            model_choice = input_fn(
                "Ruta del modelo base (deja vacío para usar el modelo activo): "
            ).strip()
            save_choice = input_fn(
                "Ruta para guardar el modelo reentrenado (deja vacío para autogenerar): "
            ).strip()
            activate_ans = input_fn("¿Activar tras reentrenar? (s/n): ").strip().lower()
            do_activate = activate_ans in {"s", "si", "sí", "y", "yes"}

            try:
                result = retrain_model_from_csv(
                    csv_path,
                    model_path=model_choice or None,
                    state_file=state_file,
                    output_path=save_choice or None,
                    activate_after_retrain=do_activate,
                )
                output_fn(f"\n[OK] Reentrenamiento completado con '{csv_path}'.")
                output_fn(f"  Métricas anteriores: {result['previous_metrics']}")
                output_fn(f"  Métricas nuevas    : {result['new_metrics']}")
                output_fn(f"  ¿Mejoró?           : {result['improved']}")
                if result["saved_path"]:
                    output_fn(f"  Guardado en        : {result['saved_path']}")
                if result["activated"]:
                    output_fn("  Estado             : Activado como modelo en explotación.")
            except ModelRetrainingError as exc:
                output_fn(f"[ERROR] {exc}")

        else:
            output_fn("Opción no válida. Inténtalo de nuevo.")


if __name__ == "__main__":
    run_lifecycle_console()
