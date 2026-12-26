"""Pantalla 4 (Optimizar) de la interfaz (tarea #49).

El usuario elige un modelo y el tamaño de las ventanas. Los datos se separan en
incrementos, se buscan los mejores hiperparámetros y el modelo se puede guardar.
"""

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from src.features import build_features
    from src.model_io import format_model_summary, save_model
    from src.optimizer import optimize_model_incremental
    from src.ventanas import crear_ventanas_incrementales, resumen_ventanas
except ModuleNotFoundError:
    from features import build_features
    from model_io import format_model_summary, save_model
    from optimizer import optimize_model_incremental
    from ventanas import crear_ventanas_incrementales, resumen_ventanas


class PantallaOptimizar(tk.Frame):
    """Pantalla para optimizar un modelo entrenado o cargado desde un archivo."""

    def __init__(self, contenedor, app):
        super().__init__(contenedor)
        self.app = app
        self.modelos = {}
        self.optimizado = None
        self.trabajando = False
        self.resultado_hilo = None

        self.modelo_var = tk.StringVar()
        # Valores del ejemplo de la historia: un mes, una semana y una semana
        self.dias_vars = {
            "Entrenamiento": tk.StringVar(value="30"),
            "Validación": tk.StringVar(value="7"),
            "Test": tk.StringVar(value="7"),
        }
        self._construir()

    def _construir(self):
        tk.Label(
            self, text="Optimización de Modelos", font=("Segoe UI", 14, "bold")
        ).pack(anchor="w", pady=(0, 6))

        marco_datos = tk.LabelFrame(
            self, text="1. Modelo y datos", font=("Segoe UI", 10, "bold"), padx=15, pady=6
        )
        marco_datos.pack(fill="x", pady=4)
        fila = tk.Frame(marco_datos)
        fila.pack(fill="x")
        tk.Label(fila, text="Modelo:").pack(side="left")
        self.combo_modelos = ttk.Combobox(
            fila, textvariable=self.modelo_var, state="readonly", width=42
        )
        self.combo_modelos.pack(side="left", padx=8)
        self.btn_csv = tk.Button(
            fila, text="Cargar CSV actualizado", command=self._cargar_csv
        )
        self.btn_csv.pack(side="left")
        self.lbl_datos = tk.Label(marco_datos, anchor="w")
        self.lbl_datos.pack(fill="x", pady=(4, 0))

        marco_ventanas = tk.LabelFrame(
            self,
            text="2. Tamaño de las ventanas (en días)",
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=6,
        )
        marco_ventanas.pack(fill="x", pady=4)
        for nombre, variable in self.dias_vars.items():
            tk.Label(marco_ventanas, text=f"{nombre}:").pack(side="left")
            tk.Entry(marco_ventanas, textvariable=variable, width=6).pack(
                side="left", padx=(4, 14)
            )
        self.btn_optimizar = tk.Button(
            marco_ventanas,
            text="Separar y optimizar",
            font=("Segoe UI", 10, "bold"),
            bg="#28A745",
            fg="white",
            command=self._optimizar,
        )
        self.btn_optimizar.pack(side="right")

        marco_tabla = tk.LabelFrame(
            self,
            text="3. Filas de cada conjunto por incremento",
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=6,
        )
        marco_tabla.pack(fill="x", pady=4)
        self.lbl_separacion = tk.Label(
            marco_tabla, text="Todavía no se han separado los datos.", anchor="w"
        )
        self.lbl_separacion.pack(fill="x")
        columnas = ("Incremento", "Entrenamiento", "Validación", "Test")
        zona_tabla = tk.Frame(marco_tabla)
        zona_tabla.pack(fill="x")
        self.tabla = ttk.Treeview(zona_tabla, columns=columnas, show="headings", height=4)
        for columna in columnas:
            self.tabla.heading(columna, text=columna)
            self.tabla.column(columna, width=150, anchor="center")
        barra = ttk.Scrollbar(zona_tabla, orient="vertical", command=self.tabla.yview)
        self.tabla.config(yscrollcommand=barra.set)
        barra.pack(side="right", fill="y")
        self.tabla.pack(side="left", fill="x", expand=True)

        marco_resultado = tk.LabelFrame(
            self,
            text="4. Modelo optimizado",
            font=("Segoe UI", 10, "bold"),
            padx=15,
            pady=6,
        )
        marco_resultado.pack(fill="both", expand=True, pady=4)
        self.btn_guardar = tk.Button(
            marco_resultado,
            text="Guardar modelo optimizado",
            state="disabled",
            command=self._guardar,
        )
        self.btn_guardar.pack(side="bottom", anchor="e", pady=(4, 0))
        zona_texto = tk.Frame(marco_resultado)
        zona_texto.pack(fill="both", expand=True)
        self.texto = tk.Text(
            zona_texto, height=6, font=("Consolas", 9), bg="#F8F9FA", state="disabled"
        )
        barra_texto = ttk.Scrollbar(zona_texto, orient="vertical", command=self.texto.yview)
        self.texto.config(yscrollcommand=barra_texto.set)
        barra_texto.pack(side="right", fill="y")
        self.texto.pack(side="left", fill="both", expand=True)

    def actualizar(self):
        """Pone al día la lista de modelos y los datos cargados."""
        self.modelos = dict(self.app.modelos_entrenados)
        if self.app.modelo_cargado_obj is not None:
            datos = self.app.modelo_cargado_meta
            self.modelos[f"Cargado: {self.app.modelo_cargado_ruta.name}"] = {
                "model": self.app.modelo_cargado_obj,
                "metodo": datos["metodo_predictivo"],
                "horizonte": (
                    "Medio plazo"
                    if "medio" in datos["paso_temporal"].lower()
                    else "Corto plazo"
                ),
            }
        opciones = list(self.modelos)
        self.combo_modelos["values"] = opciones
        if opciones and self.modelo_var.get() not in opciones:
            self.modelo_var.set(opciones[0])

        if self.app.csv_valido:
            self.lbl_datos.config(
                text=f"Datos: {Path(self.app.ruta_csv).name} ({len(self.app.df_datos)} filas)",
                fg="#1E7E34",
            )
        else:
            self.lbl_datos.config(text="Carga un CSV para poder optimizar.", fg="#B25900")
        if not self.trabajando:
            self.btn_optimizar.config(state="normal" if self.app.csv_valido else "disabled")

    def _cargar_csv(self):
        self.app._accion_cargar_csv()
        self.actualizar()

    def _optimizar(self):
        """Separa los datos y lanza la optimización en segundo plano."""
        info = self.modelos.get(self.modelo_var.get())
        if info is None:
            return
        try:
            dias = [int(variable.get()) for variable in self.dias_vars.values()]
        except ValueError:
            messagebox.showerror(
                "Tamaño no válido", "Los días tienen que ser números enteros."
            )
            return

        self._limpiar_resultado()
        try:
            horizonte = "medio" if info["horizonte"] == "Medio plazo" else "corto"
            datos = build_features(self.app.preparar_datos(), horizon=horizonte)
            incrementos = crear_ventanas_incrementales(datos, *dias)
        except Exception as error:
            messagebox.showerror("No se pueden separar los datos", str(error))
            return

        for fila in resumen_ventanas(incrementos).itertuples(index=False):
            self.tabla.insert("", "end", values=tuple(fila))
        self.lbl_separacion.config(
            text=f"✔ Datos separados correctamente en {len(incrementos)} incremento(s).",
            fg="#1E7E34",
        )

        # Va en otro hilo para que la ventana no se quede congelada
        self.trabajando = True
        self.resultado_hilo = None
        self.btn_optimizar.config(state="disabled", text="Optimizando...")
        self.btn_csv.config(state="disabled")
        threading.Thread(
            target=self._calcular, args=(info, datos, incrementos), daemon=True
        ).start()
        self.after(200, self._esperar_resultado, info)

    def _calcular(self, info, datos, incrementos):
        ventanas = [
            {"train": i["entrenamiento"], "val": i["validacion"], "test": i["test"]}
            for i in incrementos
        ]
        try:
            self.resultado_hilo = optimize_model_incremental(
                info["model"], datos, windows=ventanas
            )
        except Exception as error:
            self.resultado_hilo = error

    def _esperar_resultado(self, info):
        if self.resultado_hilo is None:
            self.after(200, self._esperar_resultado, info)
            return

        self.trabajando = False
        self.btn_optimizar.config(text="Separar y optimizar")
        self.btn_csv.config(state="normal")
        self.actualizar()
        resultado = self.resultado_hilo
        if isinstance(resultado, Exception):
            messagebox.showerror("Error al optimizar", str(resultado))
            return

        modelo = resultado["best_model"]
        nombre = f"{resultado['model_name']} optimizado"
        self.optimizado = {
            "model": modelo,
            "metodo": nombre,
            "horizonte": info["horizonte"],
            "metricas": resultado["metricas_test"],
        }
        # Así también sale en la pantalla Modelos
        self.app.modelos_entrenados[f"{nombre} ({info['horizonte']})"] = self.optimizado
        self.actualizar()

        resumen = format_model_summary(
            {
                "descripcion": nombre,
                "paso_temporal": info["horizonte"],
                "variable_observada": self.app.col_salida,
                "metodo_predictivo": type(modelo).__name__,
                "hiperparametros": resultado["best_params"] or modelo.get_params(),
                "metricas": resultado["metricas_test"],
            }
        ).replace("INFORMACIÓN DEL MODELO CARGADO", "INFORMACIÓN DEL MODELO OPTIMIZADO")
        self._escribir(resumen)
        self.btn_guardar.config(state="normal")
        messagebox.showinfo(
            "Optimización terminada",
            f"{nombre}: MAPE {resultado['metricas_test']['MAPE (%)']:.2f} %",
        )

    def _guardar(self):
        ruta = filedialog.asksaveasfilename(
            title="Guardar modelo optimizado",
            initialdir=str(self.app.carpeta_modelos),
            initialfile="modelo_optimizado.joblib",
            defaultextension=".joblib",
            filetypes=[("Joblib", "*.joblib"), ("Pickle", "*.pkl")],
        )
        if not ruta:
            return
        try:
            guardado = save_model(
                self.optimizado["model"],
                ruta,
                model_name=Path(ruta).stem,
                description=self.optimizado["metodo"],
                time_step=self.optimizado["horizonte"],
                target_variable=self.app.col_salida,
                metrics=self.optimizado["metricas"],
            )
        except Exception as error:
            messagebox.showerror("Error al guardar el modelo", str(error))
            return
        messagebox.showinfo("Modelo guardado", f"Se ha guardado en:\n{guardado}")

    def _limpiar_resultado(self):
        self.optimizado = None
        self.btn_guardar.config(state="disabled")
        self.tabla.delete(*self.tabla.get_children())
        self.lbl_separacion.config(text="Todavía no se han separado los datos.", fg="black")
        self._escribir("")

    def _escribir(self, contenido):
        self.texto.config(state="normal")
        self.texto.delete("1.0", tk.END)
        self.texto.insert("1.0", contenido)
        self.texto.config(state="disabled")
