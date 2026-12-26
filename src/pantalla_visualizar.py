import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    from src.forecast import forecast_from_dataframe, resample_forecast_curve
    from src.model_info import format_model_info_text, get_model_info
except ModuleNotFoundError:
    from forecast import forecast_from_dataframe, resample_forecast_curve
    from model_info import format_model_info_text, get_model_info


# Mapeo de etiquetas de la GUI -> claves válidas de resample_forecast_curve
OPCIONES_GRANULARIDAD = {
    "Hora": "1h",
    "Día": "1d",
    "Semana": "1w",
}


class PantallaVisualizar(tk.Frame):
    """Pantalla 3: Visualización de modelos y curvas de demanda (#35, #42, #44, #45)."""

    def __init__(self, parent, get_modelos_entrenados):
        """
        Args:
            parent: Contenedor Tkinter de la GUI principal.
            get_modelos_entrenados: Callable que devuelve self.modelos_entrenados
                (dict {nombre: {"model": obj, "fechas_test": ..., "y_test": ..., "prediccion": ..., ...}}).
        """
        super().__init__(parent)
        self._get_modelos_entrenados = get_modelos_entrenados

        # Estado de la pestaña de Demanda (#42, #44, #45)
        self.ruta_csv_demanda = (
            Path(__file__).resolve().parent.parent / "data" / "Dataset_Prevision_Demanda.csv"
        )
        self.df_demanda_horaria = None
        self.curva_base_df = None  # Resultado horario de forecast_from_dataframe

        # Variables de control
        self.modelo_35_var = tk.StringVar(value="")
        self.modelo_42_var = tk.StringVar(value="")
        self.gran_vars = {
            "real": tk.StringVar(value="Hora"),
            "programada": tk.StringVar(value="Hora"),
            "prevista": tk.StringVar(value="Hora"),
            "comparativa": tk.StringVar(value="Hora"),
        }

        self._construir_ui()

    def _construir_ui(self):
        tk.Label(
            self,
            text="Visualización de Modelos y Previsión de Demanda",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)

        tab_modelo = tk.Frame(notebook, padx=10, pady=10)
        tab_demanda = tk.Frame(notebook, padx=10, pady=10)

        notebook.add(tab_modelo, text="1. Gráfica e info del modelo")
        notebook.add(tab_demanda, text="2. Demanda: 4 gráficas")

        self._construir_tab_modelo(tab_modelo)
        self._construir_tab_demanda(tab_demanda)

    # ------------------------------------------------------------------
    # REFRESCO AUTOMÁTICO AL ENTRAR EN LA PESTAÑA "3. Visualizar"
    # ------------------------------------------------------------------
    def refrescar(self):
        modelos = self._get_modelos_entrenados() or {}
        nombres = list(modelos.keys())

        # Actualizar combo de #35
        self.combo_modelo_35["values"] = nombres
        if nombres:
            if self.modelo_35_var.get() not in nombres:
                self.modelo_35_var.set(nombres[0])
            self._actualizar_vista_modelo_35()
        else:
            self.modelo_35_var.set("")
            self._limpiar_vista_modelo_35()

        # Actualizar combo de #42
        self.combo_modelo_42["values"] = nombres
        if nombres and self.modelo_42_var.get() not in nombres:
            self.modelo_42_var.set(nombres[0])

    # ------------------------------------------------------------------
    # PESTAÑA 1: #35 — GRÁFICA DEL MODELO E INFORMACIÓN (src/model_info.py)
    # ------------------------------------------------------------------
    def _construir_tab_modelo(self, parent):
        barra = tk.Frame(parent)
        barra.pack(fill="x", pady=(0, 8))

        tk.Label(
            barra, text="Modelo entrenado:", font=("Segoe UI", 10, "bold")
        ).pack(side="left")

        self.combo_modelo_35 = ttk.Combobox(
            barra,
            textvariable=self.modelo_35_var,
            state="readonly",
            width=36,
        )
        self.combo_modelo_35.pack(side="left", padx=(8, 12))
        self.combo_modelo_35.bind(
            "<<ComboboxSelected>>", lambda _e: self._actualizar_vista_modelo_35()
        )

        self.lbl_aviso_35 = tk.Label(
            barra,
            text="Entrena un modelo en '2. Entrenar' para ver su gráfica.",
            font=("Segoe UI", 9, "italic"),
            fg="#B25900",
        )
        self.lbl_aviso_35.pack(side="left")

        cuerpo = tk.PanedWindow(parent, orient="horizontal", sashwidth=6)
        cuerpo.pack(fill="both", expand=True)

        # Panel izquierdo: Gráfica matplotlib (predicción + puntos reales)
        marco_graf = tk.LabelFrame(
            cuerpo,
            text="Curva predicha vs. valores reales (test)",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=6,
        )
        self.fig_35 = Figure(figsize=(6, 4), dpi=100)
        self.ax_35 = self.fig_35.add_subplot(111)
        self.canvas_35 = FigureCanvasTkAgg(self.fig_35, master=marco_graf)
        self.canvas_35.get_tk_widget().pack(fill="both", expand=True)
        cuerpo.add(marco_graf, stretch="always")

        # Panel derecho: Información del modelo (src/model_info.py)
        marco_info = tk.LabelFrame(
            cuerpo,
            text="Información del modelo",
            font=("Segoe UI", 9, "bold"),
            padx=6,
            pady=6,
            width=310,
        )
        self.txt_info_35 = tk.Text(
            marco_info,
            width=38,
            font=("Consolas", 9),
            bg="#F8F9FA",
            state="disabled",
            wrap="word",
            padx=8,
            pady=8,
        )
        scroll_info = ttk.Scrollbar(
            marco_info, orient="vertical", command=self.txt_info_35.yview
        )
        self.txt_info_35.config(yscrollcommand=scroll_info.set)
        scroll_info.pack(side="right", fill="y")
        self.txt_info_35.pack(fill="both", expand=True)
        cuerpo.add(marco_info)

    def _limpiar_vista_modelo_35(self):
        self.ax_35.clear()
        self.ax_35.set_title("Sin modelo seleccionado")
        self.ax_35.grid(True, linestyle="--", alpha=0.4)
        self.canvas_35.draw()

        self.txt_info_35.config(state="normal")
        self.txt_info_35.delete("1.0", tk.END)
        self.txt_info_35.insert(
            "1.0", "Entrena al menos un modelo en '2. Entrenar' para mostrar su información."
        )
        self.txt_info_35.config(state="disabled")
        self.lbl_aviso_35.config(
            text="Entrena un modelo en '2. Entrenar' para ver su gráfica.",
            fg="#B25900",
        )

    def _actualizar_vista_modelo_35(self):
        nombre = self.modelo_35_var.get()
        modelos = self._get_modelos_entrenados() or {}
        datos = modelos.get(nombre)
        if not datos:
            self._limpiar_vista_modelo_35()
            return

        # --- Gráfica: curva predicha + puntos reales encima ---
        self.ax_35.clear()
        fechas = datos.get("fechas_test")
        y_test = datos.get("y_test")
        prediccion = datos.get("prediccion")

        if y_test is not None and prediccion is not None:
            eje_x = (
                pd.to_datetime(fechas)
                if fechas is not None
                else np.arange(len(y_test))
            )
            self.ax_35.plot(
                eje_x,
                prediccion,
                label="Predicción",
                color="#0066CC",
                linewidth=1.8,
            )
            self.ax_35.scatter(
                eje_x,
                y_test,
                label="Valores reales",
                color="#D9534F",
                s=18,
                zorder=5,
                alpha=0.85,
            )
            self.ax_35.set_title(f"Modelo: {nombre}")
            self.ax_35.set_xlabel("Fecha" if fechas is not None else "Índice")
            self.ax_35.set_ylabel("Demanda (MW)")
            self.ax_35.legend(loc="best")
            self.ax_35.grid(True, linestyle="--", alpha=0.4)
            self.fig_35.autofmt_xdate()
            self.lbl_aviso_35.config(text=f"✔ Mostrando {nombre}", fg="#1E7E34")
        else:
            self.ax_35.set_title(
                f"{nombre} (sin datos fechas_test / y_test / prediccion)"
            )
            self.lbl_aviso_35.config(
                text="⚠ Faltan fechas_test, y_test o prediccion en el modelo.",
                fg="#B25900",
            )

        self.fig_35.tight_layout()
        self.canvas_35.draw()

        # --- Información del modelo con src/model_info.py ---
        modelo_obj = datos.get("model")
        metadata = {
            "nombre_modelo": nombre,
            "metodo_prediccion": datos.get("metodo", nombre),
            "descripcion": datos.get("descripcion", f"Modelo {nombre} entrenado desde la GUI"),
            "paso_temporal": datos.get("horizonte", "No especificado"),
            "variable_observada": datos.get("target", "demanda"),
            "metricas": datos.get("metricas", {}),
            "metrica_general": datos.get("metrica_general"),
            "hiperparametros": datos.get("hiperparametros"),
            "caracteristicas": datos.get("caracteristicas", []),
        }
        try:
            if modelo_obj is not None:
                info = get_model_info(modelo_obj, metadata=metadata)
                texto_info = format_model_info_text(info)
            else:
                texto_info = "No hay objeto de modelo disponible para extraer información."
        except Exception as err:
            texto_info = f"No se pudo obtener la información del modelo:\n{err}"

        self.txt_info_35.config(state="normal")
        self.txt_info_35.delete("1.0", tk.END)
        self.txt_info_35.insert("1.0", texto_info)
        self.txt_info_35.config(state="disabled")

    # ------------------------------------------------------------------
    # PESTAÑA 2: #42, #44, #45 — DATOS DE DEMANDA + 4 GRÁFICAS + GRANULARIDAD
    # ------------------------------------------------------------------
    def _construir_tab_demanda(self, parent):
        barra = tk.Frame(parent)
        barra.pack(fill="x", pady=(0, 6))

        tk.Button(
            barra,
            text="Cargar CSV demanda",
            font=("Segoe UI", 9, "bold"),
            bg="#0066CC",
            fg="white",
            padx=10,
            pady=3,
            command=self._accion_cargar_csv_demanda,
        ).pack(side="left")

        tk.Label(barra, text="  Modelo prevista:", font=("Segoe UI", 9)).pack(
            side="left"
        )
        self.combo_modelo_42 = ttk.Combobox(
            barra,
            textvariable=self.modelo_42_var,
            state="readonly",
            width=26,
        )
        self.combo_modelo_42.pack(side="left", padx=(6, 10))

        tk.Button(
            barra,
            text="Generar 4 gráficas",
            font=("Segoe UI", 9, "bold"),
            bg="#28A745",
            fg="white",
            padx=12,
            pady=3,
            command=self._generar_curvas_demanda,
        ).pack(side="left")

        self.lbl_estado_42 = tk.Label(
            barra,
            text="Usa Dataset_Prevision_Demanda.csv (media horaria de Real y Programada).",
            font=("Segoe UI", 9),
            fg="#555555",
            padx=10,
        )
        self.lbl_estado_42.pack(side="left")

        # Cuadrícula 2x2 con las 4 gráficas y desplegable de granularidad en cada una (#44, #45)
        grid_frame = tk.Frame(parent)
        grid_frame.pack(fill="both", expand=True)
        grid_frame.rowconfigure(0, weight=1)
        grid_frame.rowconfigure(1, weight=1)
        grid_frame.columnconfigure(0, weight=1)
        grid_frame.columnconfigure(1, weight=1)

        self.graficas_demanda = {}
        config_paneles = [
            ("real", "1. Demanda Real", 0, 0),
            ("programada", "2. Demanda Programada", 0, 1),
            ("prevista", "3. Demanda Prevista (Modelo)", 1, 0),
            ("comparativa", "4. Comparativa (Real + Programada + Prevista)", 1, 1),
        ]

        for clave, titulo, fila, col in config_paneles:
            marco = tk.LabelFrame(
                grid_frame, text=titulo, font=("Segoe UI", 9, "bold"), padx=4, pady=4
            )
            marco.grid(row=fila, column=col, sticky="nsew", padx=4, pady=4)

            cab = tk.Frame(marco)
            cab.pack(fill="x")
            tk.Label(cab, text="Granularidad:", font=("Segoe UI", 8)).pack(side="left")
            combo = ttk.Combobox(
                cab,
                textvariable=self.gran_vars[clave],
                values=list(OPCIONES_GRANULARIDAD.keys()),
                state="readonly",
                width=10,
            )
            combo.pack(side="left", padx=4)
            combo.bind(
                "<<ComboboxSelected>>",
                lambda _e, c=clave: self._dibujar_grafica_individual(c),
            )

            fig = Figure(figsize=(4.5, 2.4), dpi=90)
            ax = fig.add_subplot(111)
            canvas = FigureCanvasTkAgg(fig, master=marco)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            self.graficas_demanda[clave] = (fig, ax, canvas)

    def _accion_cargar_csv_demanda(self):
        carpeta_data = Path(__file__).resolve().parent.parent / "data"
        ruta = filedialog.askopenfilename(
            title="Seleccionar Dataset_Prevision_Demanda.csv",
            initialdir=str(carpeta_data) if carpeta_data.exists() else ".",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if not ruta:
            return
        self.ruta_csv_demanda = Path(ruta)
        self._cargar_y_promediar_csv_demanda()

    def _cargar_y_promediar_csv_demanda(self):
        """#42: Lee el CSV de 5 minutos y calcula la media por hora de Real y Programada."""
        if not self.ruta_csv_demanda.exists():
            messagebox.showerror(
                "Archivo no encontrado",
                f"No se encontró el archivo:\n{self.ruta_csv_demanda}",
            )
            return False

        try:
            df = pd.read_csv(self.ruta_csv_demanda, sep=None, engine="python")
            df.columns = [str(c).strip().lower() for c in df.columns]

            col_fecha = "hora" if "hora" in df.columns else "fecha"
            if col_fecha not in df.columns or "real" not in df.columns or "programada" not in df.columns:
                raise ValueError(
                    "El CSV debe contener las columnas 'Hora' (o 'fecha'), 'Real' y 'Programada'."
                )

            df[col_fecha] = pd.to_datetime(df[col_fecha], errors="coerce")
            df["real"] = pd.to_numeric(df["real"], errors="coerce")
            df["programada"] = pd.to_numeric(df["programada"], errors="coerce")
            df = df.dropna(subset=[col_fecha, "real", "programada"]).sort_values(col_fecha)

            # Media horaria (pasando de cada 5 min a 1 hora)
            df_hora = (
                df.set_index(col_fecha)[["real", "programada"]]
                .resample("1h")
                .mean()
                .dropna()
                .reset_index()
                .rename(columns={col_fecha: "fecha", "real": "demanda"})
            )

            self.df_demanda_horaria = df_hora
            self.lbl_estado_42.config(
                text=f"✔ {os.path.basename(self.ruta_csv_demanda)} ({len(df_hora)} horas)",
                fg="#1E7E34",
            )
            return True
        except Exception as err:
            messagebox.showerror(
                "Error al leer CSV de demanda",
                f"No se pudo procesar el archivo:\n{err}",
            )
            return False

    def _generar_curvas_demanda(self):
        """#44: Usa forecast_from_dataframe de src/forecast.py para calcular las curvas."""
        if self.df_demanda_horaria is None:
            if not self._cargar_y_promediar_csv_demanda():
                return

        modelos = self._get_modelos_entrenados() or {}
        nombre_modelo = self.modelo_42_var.get()
        if not nombre_modelo or nombre_modelo not in modelos:
            messagebox.showwarning(
                "Sin modelo",
                "Entrena un modelo en '2. Entrenar' y selecciónalo en 'Modelo prevista'.",
            )
            return

        modelo_obj = modelos[nombre_modelo].get("model")
        if modelo_obj is None:
            messagebox.showerror(
                "Modelo inválido",
                "El modelo seleccionado no contiene un estimador válido.",
            )
            return

        try:
            self.curva_base_df = forecast_from_dataframe(
                model=modelo_obj,
                df_clean=self.df_demanda_horaria,
                date_col="fecha",
                target_col="demanda",
                programmed_col="programada",
                granularity="original",
            )
            for clave in self.graficas_demanda:
                self._dibujar_grafica_individual(clave)

            self.lbl_estado_42.config(
                text=f"✔ Gráficas generadas con '{nombre_modelo}' ({len(self.curva_base_df)} puntos horarios)",
                fg="#1E7E34",
            )
        except Exception as err:
            messagebox.showerror(
                "Error al generar previsión",
                f"Error en forecast_from_dataframe:\n{err}",
            )

    def _dibujar_grafica_individual(self, clave):
        """#45: Remuestrea con resample_forecast_curve según el desplegable de cada gráfica."""
        fig, ax, canvas = self.graficas_demanda[clave]
        ax.clear()

        if self.curva_base_df is None or self.curva_base_df.empty:
            ax.set_title("Pulsa 'Generar 4 gráficas'")
            ax.grid(True, linestyle="--", alpha=0.3)
            canvas.draw()
            return

        etiqueta = self.gran_vars[clave].get()
        gran = OPCIONES_GRANULARIDAD.get(etiqueta, "1h")
        df_plot = resample_forecast_curve(self.curva_base_df, granularity=gran)
        x = pd.to_datetime(df_plot["fecha"])

        if clave == "real" and "demanda_real" in df_plot.columns:
            ax.plot(x, df_plot["demanda_real"], color="#2CA02C", label="Real", linewidth=1.4)
        elif clave == "programada" and "demanda_programada" in df_plot.columns:
            ax.plot(
                x,
                df_plot["demanda_programada"],
                color="#FF7F0E",
                label="Programada",
                linewidth=1.4,
            )
        elif clave == "prevista" and "demanda_prevista" in df_plot.columns:
            ax.plot(
                x,
                df_plot["demanda_prevista"],
                color="#1F77B4",
                label="Prevista",
                linewidth=1.4,
            )
        elif clave == "comparativa":
            if "demanda_real" in df_plot.columns:
                ax.plot(
                    x, df_plot["demanda_real"], color="#2CA02C", label="Real", linewidth=1.3
                )
            if "demanda_programada" in df_plot.columns:
                ax.plot(
                    x,
                    df_plot["demanda_programada"],
                    color="#FF7F0E",
                    label="Programada",
                    linewidth=1.3,
                )
            if "demanda_prevista" in df_plot.columns:
                ax.plot(
                    x,
                    df_plot["demanda_prevista"],
                    color="#1F77B4",
                    label="Prevista",
                    linewidth=1.3,
                )

        ax.set_ylabel("MW", fontsize=8)
        ax.tick_params(axis="both", labelsize=7)
        ax.legend(loc="best", fontsize=7)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.autofmt_xdate()
        fig.tight_layout()
        canvas.draw()