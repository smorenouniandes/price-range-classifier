# Clasificador de rango de precio (`priceRange`)

Prueba técnica — Científico de Datos. Modelo que predice el **rango de precio** de un
inmueble a partir de sus características, empaquetado para que otra persona lo entrene y
lo ejecute.

---

## 1. Descripción general del problema y de la solución

Una plataforma inmobiliaria recibe cada semana un lote de inmuebles y necesita estimar el
rango de precio de cada uno para decidir a cuáles dedicar revisión humana detallada. La
variable objetivo, `priceRange`, es un conjunto de **5 rangos** (`0-250000`, `250000-350000`,
`350000-450000`, `450000-650000`, `650000+`), así que el problema se modela como
**clasificación multiclase**.

**Solución:** un `Pipeline` de scikit-learn que combina preprocesamiento
(`ColumnTransformer`) y un clasificador **LightGBM**, serializado completo para evitar
training/serving skew. La selección de modelo (Dummy → Regresión logística → LightGBM) y la
evaluación (F1 macro + matriz de confusión + lectura ordinal del error) están en el notebook
de la Fase 1. El código de producción vive en `src/`, con la configuración separada en
`config.yaml` para que un cambio de comportamiento (columnas, hiperparámetros, rutas) no toque
el código.

```
.
├── notebooks/01_exploration_modeling.ipynb   # Fase 1: EDA, experimentación, evaluación
├── src/                                       # Fase 2: código del sistema
│   ├── config.py      # carga y valida config.yaml
│   ├── data.py        # carga + validación de esquema + saneo defensivo opcional
│   ├── features.py    # ColumnTransformer desde la config
│   ├── pipeline.py    # Pipeline(preprocesador + LightGBM)
│   ├── train.py       # CLI de entrenamiento
│   └── predict.py     # CLI de inferencia
├── models/            # artefacto del modelo (no versionado)
├── tests/             # pruebas unitarias
├── docs/architecture.pdf   # Parte 2: diagrama del sistema en batch
├── config.yaml
├── pyproject.toml / uv.lock
└── data/              # aquí va challenge_train.csv (no versionado)
```

---

## 2. Entorno de ejecución

- **Python:** 3.11 o superior (desarrollado con 3.12).
- **Gestor de dependencias:** [uv](https://docs.astral.sh/uv/).
- **Crear el entorno** (instala dependencias exactas desde `uv.lock`):

  ```bash
  uv sync --extra dev
  ```

> **macOS:** LightGBM necesita la librería OpenMP en tiempo de ejecución. Si al importar
> aparece `Library not loaded: @rpath/libomp.dylib`, instálala con `brew install libomp`.

---

## 3. Cómo entrenar el modelo

Desde el dato crudo hasta el artefacto en `models/`:

```bash
uv run python -m src.train --data data/challenge_train.csv --out models/model.joblib
```

Hace validación cruzada `StratifiedKFold(5)` con F1 macro (imprime media ± desviación),
reentrena el pipeline sobre todo el dato y guarda `models/model.joblib` con el pipeline, las
clases, un snapshot de la configuración y las versiones de las librerías. Sin argumentos, usa
las rutas de `config.yaml`.

---

## 4. Cómo generar inferencias

Desde un CSV crudo (mismo esquema que `challenge_train.csv`, **sin** la columna `priceRange`)
hasta las predicciones:

```bash
uv run python -m src.predict --input data/nuevos.csv --output predicciones.csv
```

- `--input`: ruta del CSV de entrada.
- `--output`: ruta donde escribir la salida.

La salida es un CSV con dos columnas: **`uid`** y **`priceRange`** (la clase predicha). Tiene
tantas filas como el CSV de entrada. Si falta una columna requerida, el comando falla con un
mensaje que la nombra.

---

## 5. Dónde colocar `challenge_train.csv`

El dataset **no se incluye en el repositorio**. Colócalo en:

```
data/challenge_train.csv
```

Esa es la ruta por defecto en `config.yaml`. Si usas otra, pásala con `--data` al entrenar.

---

## 6. Declaración de uso de IA generativa

- **Herramienta:** Kiro (asistente de IA).
- **Tipo de uso:** ayuda conceptual, EDA inicial, diseño de la solución, generación de código
  y boilerplate, y revisión.
- **Flujo de trabajo:** se analizó el enunciado y el dato, se acordó el enfoque (clasificación
  multiclase, LightGBM, `StratifiedKFold`, configuración externa, pipeline serializado), se
  implementó por tareas con verificación (cada módulo con su prueba), se entrenó y se evaluó el
  modelo, y se redactó la documentación y el diagrama de arquitectura. Las decisiones de
  modelado y los supuestos se revisaron y validaron manualmente.

---

## 7. Limitaciones y retos encontrados

- **Sin columna temporal:** no se pudo validar con un split temporal; se usó `StratifiedKFold`.
  En producción las predicciones son sobre lotes futuros (ver el diagrama de la Parte 2).
- **`city` casi constante** (98,98% "austin"): aporta poca señal propia; la ubicación real la
  dan `latitude`/`longitude`.
- **`description` no utilizada:** señal de texto sin explotar, excluida por complejidad y
  reproducibilidad. Es un supuesto propio, no una exigencia del enunciado.
- **Corrupción de decimales en copias de Google Sheets:** una copia del CSV vía Google Sheets
  puede convertir los decimales en texto con puntos de miles falsos. `src/data.py` incluye un
  saneo defensivo (`sanitize_numeric_thousands`) **apagado por defecto**; es una reparación con
  pérdida, así que lo recomendable es entrenar con el CSV original.
- **Dependencia de OpenMP en macOS** para LightGBM (ver sección 2).

---

## 8. Próximos pasos

- Explotar `description` con TF-IDF o embeddings, controlando la posible fuga de precio.
- Features geográficas derivadas: clusters de zona, distancia a puntos de interés.
- Modelo ordinal explícito que penalice los saltos de clase grandes.
- Calibración de probabilidades para priorizar la revisión humana por incertidumbre.

---

## Pruebas

```bash
uv run python -m pytest -q
```
