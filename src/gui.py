import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

# Aseguramos las importaciones tanto con `python -m src.gui` como con `python src/gui.py`
try:
    from src.data_loader import load_demand_csv, split_train_test
    from src.features import build_features
    from src.pantalla_visualizar import PantallaVisualizar
    from src.model_io import (
        ModelSerializationError,
        format_model_summary,
        load_model,
        save_model,
    )
    from src.model_lifecycle import (
        DEFAULT_STATE_FILE,
        ModelActivationError,
        activate_model,
        get_active_model_info,
    )
    from src.models import AVAILABLE_MODELS, train_and_evaluate_models
    from src.pantalla_optimizar import PantallaOptimizar
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parent))
    from data_loader import load_demand_csv, split_train_test
    from pantalla_visualizar import PantallaVisualizar
    from features import build_features
    from model_io import (
        ModelSerializationError,
        format_model_summary,
        load_model,
        save_model,
    )
    from model_lifecycle import (
        DEFAULT_STATE_FILE,
        ModelActivationError,
        activate_model,
        get_active_model_info,
    )
    from models import AVAILABLE_MODELS, train_and_evaluate_models
    from pantalla_optimizar import PantallaOptimizar


class AplicacionPrediccionREE(tk.Tk):
    """Interfaz gráfica principal alineada con flujo_interaccion.md (Tareas #23, #29 y #33).

    Implementa:
    - Pantalla 1 (Datos): Carga y validación de CSV + selección de columnas de entrada y salida.
    - Pantalla 2 (Entrenar): Selección de horizonte y modelos reales + tabla de métricas.
    - Pantalla 5 (Modelos): Guardar, cargar y activar modelos en explotación.
    """

    def __init__(self, callback_entrenar=None):
        super().__init__()
        self.title("Sistema de Previsión de Demanda y Renovable - REE")
        self.geometry("960x700")
        self.minsize(840, 600)

        self.callback_entrenar = callback_entrenar
        self.carpeta_modelos = Path(__file__).resolve().parent.parent / "models"
        self.carpeta_modelos.mkdir(parents=True, exist_ok=True)

        # Estado compartido: Datos y Entrenamiento (HU #1)
        self.df_datos = None
        self.ruta_csv = None
        self.csv_valido = False
        self.modelos_entrenados = {}

        # Estado de columnas seleccionadas (Tarea #33)
        self.columnas_csv = []
        self.col_entrada_var = tk.StringVar(value="fecha")
        self.col_salida_var = tk.StringVar(value="demanda")
        self.col_entrada = "fecha"
        self.col_salida = "demanda"

        # Estado compartido: Persistencia y Ciclo de vida (HU #2 - Tarea #29)
        self.modelo_cargado_obj = None
        self.modelo_cargado_meta = None
        self.modelo_cargado_ruta = None

        # Variables de control Pantalla 2
        self.horizonte_var = tk.StringVar(value="Corto plazo")
        # Los modelos salen de models.py, así la interfaz solo ofrece los que existen
        self.modelos_vars = {
            nombre: tk.BooleanVar(value=True) for nombre in AVAILABLE_MODELS
        }

        # Variables de control Pantalla 5 (Modelos)
        self.modelo_a_guardar_var = tk.StringVar(value="")
        self.nombre_guardado_var = tk.StringVar(value="modelo_demanda_v1")
        self.formato_guardado_var = tk.StringVar(value="joblib")

        self._crear_menu_navegacion()
        self._crear_contenedor_pantallas()
        self._refrescar_banner_modelo_activo()
        self.mostrar_pantalla("Datos")

    # ------------------------------------------------------------------
    # BARRA DE NAVEGACIÓN SUPERIOR (Según diagrama de flujo_interaccion.md)
    # ------------------------------------------------------------------
    def _crear_menu_navegacion(self):
        barra_menu = tk.Frame(self, bg="#1B365D", height=45)
        barra_menu.pack(side="top", fill="x")

        self.botones_menu = {}
        pantallas = [
            ("1. Datos", "Datos", True),
            ("2. Entrenar", "Entrenar", True),
            ("3. Visualizar", "Visualizar", True),
            ("4. Optimizar", "Optimizar", False),
            ("5. Modelos", "Modelos", True),
        ]

        for texto, clave, habilitada in pantallas:
            btn = tk.Button(
                barra_menu,
                text=texto,
                font=("Segoe UI", 10, "bold"),
                bg="#1B365D",
                fg="white" if habilitada else "#8FA3BF",
                activebackground="#2C5282",
                activeforeground="white",
                bd=0,
                padx=16,
                pady=10,
                state="normal" if habilitada else "disabled",
                command=lambda c=clave: self.mostrar_pantalla(c),
            )
            btn.pack(side="left")
            self.botones_menu[clave] = btn

    def _crear_contenedor_pantallas(self):
        self.contenedor = tk.Frame(self, padx=20, pady=15)
        self.contenedor.pack(fill="both", expand=True)

        self.pantallas = {
            "Datos": self._construir_pantalla_datos(),
            "Entrenar": self._construir_pantalla_entrenar(),
            "Optimizar": PantallaOptimizar(self.contenedor, self),
            "Modelos": self._construir_pantalla_modelos(),
            "Visualizar": PantallaVisualizar(self.contenedor, lambda: self.modelos_entrenados),
        }

    def mostrar_pantalla(self, nombre_pantalla):
        for frame in self.pantallas.values():
            frame.pack_forget()

        for clave, btn in self.botones_menu.items():
            if btn["state"] != "disabled":
                btn.config(bg="#2C5282" if clave == nombre_pantalla else "#1B365D")

        if nombre_pantalla == "Modelos":
            self._actualizar_combo_modelos_entrenados()
            self._refrescar_banner_modelo_activo()
        elif nombre_pantalla == "Optimizar":
            self.pantallas["Optimizar"].actualizar()
        elif nombre_pantalla == "Visualizar":
            self.pantallas["Visualizar"].refrescar()

        self.pantallas[nombre_pantalla].pack(fill="both", expand=True)

    def _habilitar_optimizar(self):
        """Activa la pantalla Optimizar cuando ya hay un modelo entrenado o cargado."""
        if self.modelos_entrenados or self.modelo_cargado_obj is not None:
            self.botones_menu["Optimizar"].config(state="normal", fg="white")

    # ------------------------------------------------------------------
    # PANTALLA 1: DATOS (Carga de CSV + Selección de columnas - Tarea #33)
    # ------------------------------------------------------------------
    def _construir_pantalla_datos(self):
        frame = tk.Frame(self.contenedor)

        tk.Label(
            frame,
            text="Carga y Validación de Datos de Demanda (CSV)",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        panel_carga = tk.Frame(frame)
        panel_carga.pack(fill="x", pady=5)

        btn_cargar = tk.Button(
            panel_carga,
            text="Cargar CSV",
            font=("Segoe UI", 10, "bold"),
            bg="#0066CC",
            fg="white",
            padx=16,
            pady=6,
            command=self._accion_cargar_csv,
        )
        btn_cargar.pack(side="left")

        self.lbl_estado_csv = tk.Label(
            panel_carga,
            text="Estado: Ningún archivo cargado.",
            font=("Segoe UI", 10),
            fg="#555555",
            padx=12,
        )
        self.lbl_estado_csv.pack(side="left")

        # Panel de selección de columnas (Tarea #33)
        marco_columnas = tk.LabelFrame(
            frame,
            text="Selección de columnas de entrada y salida",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=8,
        )
        marco_columnas.pack(fill="x", pady=(8, 4))

        tk.Label(
            marco_columnas,
            text="Entrada (fecha/tiempo):",
            font=("Segoe UI", 9),
        ).pack(side="left")

        self.combo_col_entrada = ttk.Combobox(
            marco_columnas,
            textvariable=self.col_entrada_var,
            state="readonly",
            width=20,
        )
        self.combo_col_entrada.pack(side="left", padx=(6, 16))

        tk.Label(
            marco_columnas,
            text="Salida (objetivo):",
            font=("Segoe UI", 9),
        ).pack(side="left")

        self.combo_col_salida = ttk.Combobox(
            marco_columnas,
            textvariable=self.col_salida_var,
            state="readonly",
            width=20,
        )
        self.combo_col_salida.pack(side="left", padx=(6, 16))

        self.btn_aplicar_columnas = tk.Button(
            marco_columnas,
            text="Aplicar columnas",
            font=("Segoe UI", 9, "bold"),
            bg="#1B365D",
            fg="white",
            padx=12,
            pady=2,
            state="disabled",
            command=self._aplicar_y_cargar_csv,
        )
        self.btn_aplicar_columnas.pack(side="left")

        marco_tabla = tk.LabelFrame(
            frame,
            text="Vista previa de la serie temporal (primeras filas validadas)",
            padx=10,
            pady=10,
        )
        marco_tabla.pack(fill="both", expand=True, pady=(12, 5))

        scroll_y = ttk.Scrollbar(marco_tabla, orient="vertical")
        scroll_x = ttk.Scrollbar(marco_tabla, orient="horizontal")

        self.tabla_preview = ttk.Treeview(
            marco_tabla,
            yscrollcommand=scroll_y.set,
            xscrollcommand=scroll_x.set,
            show="headings",
        )
        scroll_y.config(command=self.tabla_preview.yview)
        scroll_x.config(command=self.tabla_preview.xview)

        scroll_y.pack(side="right", fill="y")
        scroll_x.pack(side="bottom", fill="x")
        self.tabla_preview.pack(fill="both", expand=True)

        self.btn_ir_entrenar = tk.Button(
            frame,
            text="Ir a Entrenar →",
            font=("Segoe UI", 10, "bold"),
            state="disabled",
            command=lambda: self.mostrar_pantalla("Entrenar"),
        )
        self.btn_ir_entrenar.pack(anchor="e", pady=(10, 0))

        return frame

    def _accion_cargar_csv(self):
        carpeta_inicial = Path(__file__).resolve().parent.parent / "data"
        ruta = filedialog.askopenfilename(
            title="Seleccionar archivo CSV de demanda",
            initialdir=str(carpeta_inicial) if carpeta_inicial.exists() else ".",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return

        try:
            # Leemos solo las cabeceras para poblar los desplegables de columnas
            cabecera = pd.read_csv(ruta, sep=None, engine="python", nrows=0)
            columnas = [str(c).strip().lower() for c in cabecera.columns]
            if len(columnas) < 2:
                raise ValueError(
                    "El CSV debe tener al menos 2 columnas (entrada y salida)."
                )

            self.ruta_csv = ruta
            self.columnas_csv = columnas
            self.combo_col_entrada["values"] = columnas
            self.combo_col_salida["values"] = columnas
            self.btn_aplicar_columnas.config(state="normal")

            # Preselección inteligente por defecto
            self.col_entrada_var.set("fecha" if "fecha" in columnas else columnas[0])
            if "demanda" in columnas:
                self.col_salida_var.set("demanda")
            else:
                self.col_salida_var.set(
                    columnas[1] if len(columnas) > 1 else columnas[0]
                )

            self._aplicar_y_cargar_csv()

        except ValueError as error_validacion:
            self._resetear_estado_csv(str(error_validacion))
        except Exception as error_inesperado:
            self._resetear_estado_csv(f"Error al leer el archivo: {error_inesperado}")

    def _aplicar_y_cargar_csv(self):
        if not self.ruta_csv:
            return

        col_in = self.col_entrada_var.get().strip().lower()
        col_out = self.col_salida_var.get().strip().lower()

        if col_in == col_out:
            messagebox.showwarning(
                "Columnas inválidas",
                "La columna de entrada y la de salida deben ser distintas.",
            )
            return

        try:
            df = load_demand_csv(
                self.ruta_csv,
                date_col=col_in,
                target_col=col_out,
            )
            self.df_datos = df
            self.csv_valido = True
            self.col_entrada = col_in
            self.col_salida = col_out

            self.lbl_estado_csv.config(
                text=(
                    f"✔ Archivo válido: {os.path.basename(self.ruta_csv)} "
                    f"({len(df)} registros | {col_in} → {col_out})"
                ),
                fg="#1E7E34",
            )
            self._mostrar_primeras_filas(df.head(15))
            self._actualizar_estado_entrenamiento(habilitado=True)

        except ValueError as error_validacion:
            self._resetear_estado_csv(str(error_validacion))
        except Exception as error_inesperado:
            self._resetear_estado_csv(f"Error al leer el archivo: {error_inesperado}")

    def preparar_datos(self):
        """Deja solo las columnas elegidas, con los nombres que usan los modelos.

        Los datasets del cliente van cada 5 minutos y los modelos trabajan por
        horas, así que en ese caso se calcula la media de cada hora.
        """
        datos = self.df_datos[[self.col_entrada, self.col_salida]].copy()
        datos.columns = ["fecha", "demanda"]
        if datos["fecha"].diff().median() < pd.Timedelta(hours=1):
            datos = datos.resample("h", on="fecha")["demanda"].mean()
            datos = datos.dropna().reset_index()
        return datos

    def _resetear_estado_csv(self, mensaje_error):
        self.df_datos = None
        self.ruta_csv = None
        self.csv_valido = False
        self.columnas_csv = []
        self.combo_col_entrada["values"] = ()
        self.combo_col_salida["values"] = ()
        self.btn_aplicar_columnas.config(state="disabled")
        self._limpiar_tabla()
        self._actualizar_estado_entrenamiento(habilitado=False)

        self.lbl_estado_csv.config(
            text="✖ CSV inválido. Selecciona otro archivo.",
            fg="#C82333",
        )
        messagebox.showerror(
            "Error de validación de CSV",
            f"{mensaje_error}\n\nPor favor, selecciona un archivo CSV válido con columnas de entrada y salida.",
        )

    def _mostrar_primeras_filas(self, df_head):
        self._limpiar_tabla()
        columnas = list(df_head.columns)
        self.tabla_preview["columns"] = columnas

        for col in columnas:
            self.tabla_preview.heading(col, text=col)
            self.tabla_preview.column(col, width=180, anchor="center")

        for _, fila in df_head.iterrows():
            valores = [str(fila[col]) for col in columnas]
            self.tabla_preview.insert("", "end", values=valores)

    def _limpiar_tabla(self):
        self.tabla_preview.delete(*self.tabla_preview.get_children())
        self.tabla_preview["columns"] = ()

    # ------------------------------------------------------------------
    # PANTALLA 2: ENTRENAR (Horizonte Corto/Medio plazo + Modelos)
    # ------------------------------------------------------------------
    def _construir_pantalla_entrenar(self):
        frame = tk.Frame(self.contenedor)

        tk.Label(
            frame,
            text="Configuración de Horizonte y Selección de Modelos",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w", pady=(0, 5))

        self.lbl_aviso_csv = tk.Label(
            frame,
            text="⚠ Carga primero un CSV válido en '1. Datos' para habilitar el entrenamiento.",
            font=("Segoe UI", 9, "italic"),
            fg="#B25900",
        )
        self.lbl_aviso_csv.pack(anchor="w", pady=(0, 15))

        marco_horizonte = tk.LabelFrame(
            frame,
            text="1. Seleccionar horizonte de predicción",
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=10,
        )
        marco_horizonte.pack(fill="x", pady=8)

        tk.Radiobutton(
            marco_horizonte,
            text="Corto plazo",
            variable=self.horizonte_var,
            value="Corto plazo",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=2)

        tk.Radiobutton(
            marco_horizonte,
            text="Medio plazo",
            variable=self.horizonte_var,
            value="Medio plazo",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=2)

        marco_modelos = tk.LabelFrame(
            frame,
            text="2. Elegir modelos a entrenar",
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=10,
        )
        marco_modelos.pack(fill="x", pady=8)

        for nombre_modelo, var in self.modelos_vars.items():
            tk.Checkbutton(
                marco_modelos,
                text=nombre_modelo,
                variable=var,
                font=("Segoe UI", 10),
            ).pack(anchor="w", pady=2)

        self.btn_entrenar = tk.Button(
            frame,
            text="Entrenar",
            font=("Segoe UI", 11, "bold"),
            bg="#28A745",
            fg="white",
            pady=8,
            state="disabled",
            command=self._accion_entrenar,
        )
        self.btn_entrenar.pack(fill="x", pady=(10, 0))

        marco_metricas = tk.LabelFrame(
            frame,
            text="3. Métricas en el conjunto de test (de mejor a peor)",
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=8,
        )
        marco_metricas.pack(fill="both", expand=True, pady=(10, 0))

        columnas = ("Modelo", "MAE", "RMSE", "MAPE (%)")
        self.tabla_metricas = ttk.Treeview(
            marco_metricas, columns=columnas, show="headings", height=4
        )
        for col in columnas:
            self.tabla_metricas.heading(col, text=col)
            self.tabla_metricas.column(col, width=150, anchor="center")
        self.tabla_metricas.pack(fill="both", expand=True)

        return frame

    def _actualizar_estado_entrenamiento(self, habilitado):
        estado = "normal" if habilitado else "disabled"
        self.btn_entrenar.config(state=estado)
        self.btn_ir_entrenar.config(state=estado)
        # Las métricas de la tabla eran del CSV anterior
        self._limpiar_metricas()

        if habilitado:
            self.lbl_aviso_csv.config(
                text=f"Dataset listo: {os.path.basename(self.ruta_csv)} ({len(self.df_datos)} filas | {self.col_entrada} → {self.col_salida})",
                fg="#1E7E34",
            )
        else:
            self.lbl_aviso_csv.config(
                text="⚠ Carga primero un CSV válido en '1. Datos' para habilitar el entrenamiento.",
                fg="#B25900",
            )

    def _accion_entrenar(self):
        if not self.csv_valido:
            messagebox.showwarning(
                "Sin datos", "Debes cargar un CSV válido antes de entrenar."
            )
            return

        modelos_seleccionados = [
            nombre for nombre, var in self.modelos_vars.items() if var.get()
        ]
        if not modelos_seleccionados:
            messagebox.showwarning(
                "Sin modelos",
                "Selecciona al menos un modelo antes de pulsar Entrenar.",
            )
            return

        configuracion = {
            "ruta_csv": self.ruta_csv,
            "dataframe": self.df_datos,
            "horizonte": self.horizonte_var.get(),
            "modelos": modelos_seleccionados,
        }

        if self.callback_entrenar:
            resultados = self.callback_entrenar(configuracion)
            if isinstance(resultados, dict):
                self.modelos_entrenados.update(resultados)
                self._habilitar_optimizar()
        else:
            self._entrenar_modelos(configuracion)

    def _entrenar_modelos(self, configuracion):
        """Entrena los modelos marcados y enseña sus métricas en la tabla."""
        horizonte = configuracion["horizonte"]
        self.btn_entrenar.config(state="disabled", text="Entrenando...")
        self.update_idletasks()

        try:
            datos = build_features(
                self.preparar_datos(),
                horizon="medio" if horizonte == "Medio plazo" else "corto",
            )
            # El 80 % primero es para entrenar y el 20 % final para test
            X_train, X_test, y_train, y_test, fechas_test = split_train_test(datos)
            modelos, metricas, predicciones = train_and_evaluate_models(
                X_train, X_test, y_train, y_test, configuracion["modelos"]
            )
        except Exception as error:
            messagebox.showerror(
                "Error al entrenar",
                f"No se pudieron entrenar los modelos:\n{error}\n\n"
                "Comprueba que el CSV tiene suficientes registros.",
            )
            return
        finally:
            self.btn_entrenar.config(state="normal", text="Entrenar")

        for _, fila in metricas.iterrows():
            nombre = fila["Modelo"]
            self.modelos_entrenados[f"{nombre} ({horizonte})"] = {
                "model": modelos[nombre],
                "metodo": nombre,
                "horizonte": horizonte,
                "metricas": {
                    "MAE": float(fila["MAE"]),
                    "RMSE": float(fila["RMSE"]),
                    "MAPE (%)": float(fila["MAPE (%)"]),
                },
                # Se guardan para poder dibujar la gráfica en la pantalla Visualizar
                "fechas_test": fechas_test,
                "y_test": y_test,
                "prediccion": predicciones[nombre],
            }

        self._habilitar_optimizar()
        self._mostrar_metricas(metricas)
        mejor = metricas.iloc[0]
        messagebox.showinfo(
            "Entrenamiento completado",
            f"Se han entrenado {len(modelos)} modelo(s) con {len(X_train)} registros "
            f"y se han probado con {len(X_test)}.\n\n"
            f"Mejor modelo: {mejor['Modelo']} (MAPE {mejor['MAPE (%)']:.2f} %)\n\n"
            "Ya puedes ir a '5. Modelos' para guardarlos y activarlos.",
        )

    def _mostrar_metricas(self, metricas):
        """Rellena la tabla de métricas, que ya viene ordenada por MAPE."""
        self._limpiar_metricas()
        for _, fila in metricas.iterrows():
            self.tabla_metricas.insert(
                "",
                "end",
                values=(
                    fila["Modelo"],
                    f"{fila['MAE']:.1f}",
                    f"{fila['RMSE']:.1f}",
                    f"{fila['MAPE (%)']:.2f}",
                ),
            )

    def _limpiar_metricas(self):
        self.tabla_metricas.delete(*self.tabla_metricas.get_children())

    # ------------------------------------------------------------------
    # PANTALLA 5: MODELOS (Guardar, Cargar y Activar - Tarea #29)
    # ------------------------------------------------------------------
    def _construir_pantalla_modelos(self):
        frame = tk.Frame(self.contenedor)

        cabecera = tk.Frame(frame)
        cabecera.pack(fill="x", pady=(0, 8))

        tk.Label(
            cabecera,
            text="Gestión de Modelos (Guardar, Cargar y Activar)",
            font=("Segoe UI", 14, "bold"),
        ).pack(side="left")

        banner_activo = tk.Frame(
            frame, bg="#E8F4FD", bd=1, relief="solid", padx=12, pady=8
        )
        banner_activo.pack(fill="x", pady=(0, 12))

        tk.Label(
            banner_activo,
            text="MODELO ACTIVO EN EXPLOTACIÓN:",
            font=("Segoe UI", 9, "bold"),
            bg="#E8F4FD",
            fg="#0B5394",
        ).pack(side="left")

        self.lbl_modelo_activo = tk.Label(
            banner_activo,
            text="Ninguno",
            font=("Segoe UI", 10, "bold"),
            bg="#E8F4FD",
            fg="#1B365D",
            padx=8,
        )
        self.lbl_modelo_activo.pack(side="left")

        # --- SECCIÓN A: GUARDAR MODELO ENTRENADO ---
        marco_guardar = tk.LabelFrame(
            frame,
            text="1. Guardar modelo entrenado en models/",
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=10,
        )
        marco_guardar.pack(fill="x", pady=6)

        fila_g1 = tk.Frame(marco_guardar)
        fila_g1.pack(fill="x", pady=4)

        tk.Label(fila_g1, text="Modelo entrenado:", width=18, anchor="w").pack(
            side="left"
        )
        self.combo_modelos_entrenados = ttk.Combobox(
            fila_g1,
            textvariable=self.modelo_a_guardar_var,
            state="readonly",
            width=32,
        )
        self.combo_modelos_entrenados.pack(side="left", padx=(0, 10))

        tk.Button(
            fila_g1,
            text="Crear modelo de prueba",
            font=("Segoe UI", 8),
            command=self._crear_modelo_prueba_rapido,
        ).pack(side="left")

        fila_g2 = tk.Frame(marco_guardar)
        fila_g2.pack(fill="x", pady=4)

        tk.Label(fila_g2, text="Nombre de archivo:", width=18, anchor="w").pack(
            side="left"
        )
        tk.Entry(
            fila_g2, textvariable=self.nombre_guardado_var, width=26
        ).pack(side="left", padx=(0, 15))

        tk.Label(fila_g2, text="Formato:").pack(side="left")
        ttk.Combobox(
            fila_g2,
            textvariable=self.formato_guardado_var,
            values=["joblib", "pickle"],
            state="readonly",
            width=10,
        ).pack(side="left", padx=(5, 15))

        tk.Button(
            fila_g2,
            text="Guardar modelo",
            font=("Segoe UI", 9, "bold"),
            bg="#0066CC",
            fg="white",
            padx=14,
            pady=3,
            command=self._accion_guardar_modelo,
        ).pack(side="left")

        # --- SECCIÓN B: CARGAR Y ACTIVAR MODELO GUARDADO ---
        marco_cargar = tk.LabelFrame(
            frame,
            text="2. Cargar modelo guardado (.joblib / .pkl) y Activar",
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=10,
        )
        marco_cargar.pack(fill="both", expand=True, pady=6)

        barra_acciones = tk.Frame(marco_cargar)
        barra_acciones.pack(fill="x", pady=(0, 8))

        tk.Button(
            barra_acciones,
            text="Cargar modelo...",
            font=("Segoe UI", 10, "bold"),
            bg="#1B365D",
            fg="white",
            padx=14,
            pady=5,
            command=self._accion_cargar_modelo,
        ).pack(side="left")

        self.btn_activar_modelo = tk.Button(
            barra_acciones,
            text="Activar modelo cargado",
            font=("Segoe UI", 10, "bold"),
            bg="#28A745",
            fg="white",
            padx=14,
            pady=5,
            state="disabled",
            command=self._accion_activar_modelo,
        )
        self.btn_activar_modelo.pack(side="left", padx=10)

        self.lbl_archivo_cargado = tk.Label(
            barra_acciones,
            text="Ningún archivo cargado en memoria.",
            font=("Segoe UI", 9),
            fg="#555555",
        )
        self.lbl_archivo_cargado.pack(side="left", padx=6)

        self.txt_metadatos_modelo = tk.Text(
            marco_cargar,
            height=9,
            font=("Consolas", 9),
            bg="#F8F9FA",
            state="disabled",
            padx=10,
            pady=8,
        )
        self.txt_metadatos_modelo.pack(fill="both", expand=True)

        return frame

    def _actualizar_combo_modelos_entrenados(self):
        opciones = list(self.modelos_entrenados.keys())
        self.combo_modelos_entrenados["values"] = opciones
        if opciones and self.modelo_a_guardar_var.get() not in opciones:
            self.modelo_a_guardar_var.set(opciones[0])

    def _crear_modelo_prueba_rapido(self):
        estimador = DummyRegressor(strategy="mean")
        estimador.fit(np.array([[0], [1], [2]]), np.array([24000.0, 23500.0, 25000.0]))
        etiqueta = "Modelo Base Demo (Corto plazo)"
        self.modelos_entrenados[etiqueta] = {
            "model": estimador,
            "metodo": "DummyRegressor",
            "horizonte": "Corto plazo",
            "metricas": {"MAE": 500.0, "RMSE": 612.37},
        }
        self._actualizar_combo_modelos_entrenados()
        self._habilitar_optimizar()
        messagebox.showinfo(
            "Modelo de prueba listo",
            "Se ha creado un modelo entrenado de prueba en memoria. Ya puedes guardarlo.",
        )

    def _accion_guardar_modelo(self):
        seleccion = self.modelo_a_guardar_var.get()
        if not seleccion or seleccion not in self.modelos_entrenados:
            messagebox.showwarning(
                "Sin modelo seleccionado",
                "Entrena un modelo en la pestaña '2. Entrenar' (o pulsa 'Crear modelo de prueba') antes de guardar.",
            )
            return

        nombre = self.nombre_guardado_var.get().strip()
        if not nombre:
            messagebox.showwarning(
                "Nombre vacío", "Introduce un nombre de archivo para guardar el modelo."
            )
            return

        formato = self.formato_guardado_var.get()
        info = self.modelos_entrenados[seleccion]
        ruta_destino = self.carpeta_modelos / nombre

        try:
            ruta_guardada = save_model(
                model=info["model"],
                filepath=ruta_destino,
                model_name=nombre,
                description=f"Modelo {info['metodo']} entrenado desde GUI",
                time_step=info.get("horizonte", "Corto plazo"),
                target_variable=self.col_salida,
                metrics=info.get("metricas", {}),
                serialization_format=formato,
            )
            messagebox.showinfo(
                "Modelo guardado",
                f"El modelo se ha guardado correctamente en:\n{ruta_guardada}",
            )
        except (ModelSerializationError, Exception) as error:
            messagebox.showerror(
                "Error al guardar el modelo",
                f"No se pudo guardar el modelo:\n{error}",
            )

    def _accion_cargar_modelo(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar modelo guardado (.joblib o .pkl)",
            initialdir=str(self.carpeta_modelos),
            filetypes=[
                ("Modelos serializados", "*.joblib *.pkl"),
                ("Joblib", "*.joblib"),
                ("Pickle", "*.pkl"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not ruta:
            return

        try:
            modelo, metadatos = load_model(ruta)

            self.modelo_cargado_obj = modelo
            self.modelo_cargado_meta = metadatos
            self.modelo_cargado_ruta = Path(ruta)

            resumen = format_model_summary(metadatos)
            print("\n" + resumen + "\n")

            self._mostrar_metadatos_en_pantalla(resumen)
            self.lbl_archivo_cargado.config(
                text=f"✔ Cargado: {os.path.basename(ruta)}",
                fg="#1E7E34",
            )
            self.btn_activar_modelo.config(state="normal")
            self._habilitar_optimizar()

            messagebox.showinfo(
                "Modelo cargado correctamente",
                f"Se ha cargado el modelo '{metadatos.get('nombre_modelo', os.path.basename(ruta))}'.",
            )

        except (ModelSerializationError, Exception) as error:
            messagebox.showerror(
                "Archivo de modelo inválido",
                f"No se pudo cargar el archivo seleccionado:\n{error}\n\n"
                "La aplicación continúa operativa.",
            )

    def _mostrar_metadatos_en_pantalla(self, texto):
        self.txt_metadatos_modelo.config(state="normal")
        self.txt_metadatos_modelo.delete("1.0", tk.END)
        self.txt_metadatos_modelo.insert("1.0", texto)
        self.txt_metadatos_modelo.config(state="disabled")

    def _accion_activar_modelo(self):
        if not self.modelo_cargado_ruta or not self.modelo_cargado_ruta.exists():
            messagebox.showwarning(
                "Sin modelo cargado",
                "Carga primero un modelo válido desde disco antes de activarlo.",
            )
            return

        try:
            registro_activo = activate_model(
                model_path=self.modelo_cargado_ruta,
                state_file=DEFAULT_STATE_FILE,
                metadata_override=self.modelo_cargado_meta,
            )
            self._refrescar_banner_modelo_activo(registro_activo)
            messagebox.showinfo(
                "Modelo activado",
                f"El modelo '{registro_activo.get('nombre_modelo')}' ha pasado a ser el modelo activo en explotación.",
            )
        except (ModelActivationError, Exception) as error:
            messagebox.showerror(
                "Error al activar modelo",
                f"No se pudo activar el modelo:\n{error}",
            )

    def _refrescar_banner_modelo_activo(self, info_activo=None):
        if info_activo is None:
            try:
                info_activo = get_active_model_info(DEFAULT_STATE_FILE)
            except Exception:
                info_activo = None

        if info_activo:
            nombre = info_activo.get("nombre_modelo", "Desconocido")
            metodo = info_activo.get("metodo_prediccion", "")
            archivo = os.path.basename(info_activo.get("active_model_path", ""))
            self.lbl_modelo_activo.config(
                text=f"{nombre} [{metodo}] — ({archivo})",
                fg="#1E7E34",
            )
        else:
            self.lbl_modelo_activo.config(
                text="Ningún modelo activo configurado",
                fg="#8A4B08",
            )


if __name__ == "__main__":
    app = AplicacionPrediccionREE()
    app.mainloop()
