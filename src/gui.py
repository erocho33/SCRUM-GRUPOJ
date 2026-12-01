import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# Aseguramos que se pueda importar data_loader tanto si se ejecuta desde la raíz
# (python -m src.gui) como directamente (python src/gui.py)
try:
    from src.data_loader import load_demand_csv
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parent))
    from data_loader import load_demand_csv


class AplicacionPrediccionREE(tk.Tk):
    """Interfaz gráfica principal alineada con flujo_interaccion.md (Tarea #23).

    Implementa:
    - Pantalla 1 (Datos): Carga y validación de CSV usando `load_demand_csv`
      y visualización de las primeras filas del dataset.
    - Pantalla 2 (Entrenar): Selección de horizonte (Corto / Medio plazo),
      selección de modelos y control de activación del botón Entrenar.
    """

    def __init__(self, callback_entrenar=None):
        super().__init__()
        self.title("Sistema de Previsión de Demanda y Renovable - REE")
        self.geometry("840x580")
        self.minsize(760, 520)

        # Callback opcional para conectar con src/models.py cuando esté listo
        self.callback_entrenar = callback_entrenar

        # Estado compartido entre pantallas
        self.df_datos = None
        self.ruta_csv = None
        self.csv_valido = False

        # Variables de control de la Pantalla 2 (Entrenar)
        self.horizonte_var = tk.StringVar(value="Corto plazo")
        self.modelos_vars = {
            "ARIMA": tk.BooleanVar(value=True),
            "Random Forest": tk.BooleanVar(value=True),
            "Regresión Lineal": tk.BooleanVar(value=False),
            "Red Neuronal (MLP)": tk.BooleanVar(value=False),
        }

        self._crear_menu_navegacion()
        self._crear_contenedor_pantallas()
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
            ("3. Visualizar", "Visualizar", False),
            ("4. Optimizar", "Optimizar", False),
            ("5. Modelos", "Modelos", False),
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
        }

    def mostrar_pantalla(self, nombre_pantalla):
        for frame in self.pantallas.values():
            frame.pack_forget()

        for clave, btn in self.botones_menu.items():
            if btn["state"] != "disabled":
                btn.config(bg="#2C5282" if clave == nombre_pantalla else "#1B365D")

        self.pantallas[nombre_pantalla].pack(fill="both", expand=True)

    # ------------------------------------------------------------------
    # PANTALLA 1: DATOS (Cargar CSV -> ¿CSV correcto? -> Ver datos)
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

        # Tabla para visualizar las primeras filas ("Ver datos")
        marco_tabla = tk.LabelFrame(
            frame,
            text="Vista previa de la serie temporal (primeras filas validadas)",
            padx=10,
            pady=10,
        )
        marco_tabla.pack(fill="both", expand=True, pady=(15, 5))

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
            # Validación real delegada a src/data_loader.py
            df = load_demand_csv(ruta)

            # Flujo "Sí" del diagrama: CSV correcto -> mostrar datos y habilitar Entrenar
            self.df_datos = df
            self.ruta_csv = ruta
            self.csv_valido = True

            self.lbl_estado_csv.config(
                text=f"✔ Archivo válido: {os.path.basename(ruta)} ({len(df)} registros)",
                fg="#1E7E34",
            )
            self._mostrar_primeras_filas(df.head(15))
            self._actualizar_estado_entrenamiento(habilitado=True)

        except ValueError as error_validacion:
            # Flujo "No" del diagrama: Error -> hay que cargar otro CSV
            self._resetear_estado_csv(str(error_validacion))
        except Exception as error_inesperado:
            self._resetear_estado_csv(f"Error al leer el archivo: {error_inesperado}")

    def _resetear_estado_csv(self, mensaje_error):
        self.df_datos = None
        self.ruta_csv = None
        self.csv_valido = False
        self._limpiar_tabla()
        self._actualizar_estado_entrenamiento(habilitado=False)

        self.lbl_estado_csv.config(
            text="✖ CSV inválido. Selecciona otro archivo.",
            fg="#C82333",
        )
        messagebox.showerror(
            "Error de validación de CSV",
            f"{mensaje_error}\n\nPor favor, selecciona un archivo CSV válido (columnas 'fecha' y 'demanda').",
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

        # 1. Selector de horizonte (Corto plazo vs Medio plazo)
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

        # 2. Selector de modelos a entrenar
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

        # 3. Botón Entrenar (habilitado solo si hay CSV cargado)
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
        self.btn_entrenar.pack(fill="x", pady=(20, 0))

        return frame

    def _actualizar_estado_entrenamiento(self, habilitado):
        estado = "normal" if habilitado else "disabled"
        self.btn_entrenar.config(state=estado)
        self.btn_ir_entrenar.config(state=estado)

        if habilitado:
            self.lbl_aviso_csv.config(
                text=f"Dataset listo: {os.path.basename(self.ruta_csv)} ({len(self.df_datos)} filas)",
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
            self.callback_entrenar(configuracion)
        else:
            messagebox.showinfo(
                "Parámetros preparados para entrenamiento",
                f"Archivo: {os.path.basename(self.ruta_csv)}\n"
                f"Horizonte: {configuracion['horizonte']}\n"
                f"Modelos: {', '.join(modelos_seleccionados)}",
            )


if __name__ == "__main__":
    app = AplicacionPrediccionREE()
    app.mainloop()