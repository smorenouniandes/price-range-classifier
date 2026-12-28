"""Genera notebooks/01_exploration_modeling.ipynb a partir de celdas definidas aquí.

Mantener el notebook como código versionable y reproducible: este script lo
construye y luego se ejecuta con `jupyter nbconvert --execute`. No forma parte
del entregable en sí (el entregable es el .ipynb ejecutado), pero deja trazable
cómo se generó.
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Clasificador de rango de precio (`priceRange`)
### Fase 1 — Exploración, experimentación y selección de modelo

Prueba técnica Científico de Datos. El objetivo es predecir `priceRange`, el rango de
precio de un inmueble, a partir de sus características. Como `priceRange` es un conjunto
de **rangos** y no un número, lo tratamos como un problema de **clasificación multiclase**.

Este notebook recorre: carga y EDA, decisiones de modelado (justificadas), comparación de
modelos con validación cruzada, evaluación del modelo elegido (F1 macro + matriz de
confusión + lectura ordinal del error) y conclusiones.

> La lógica de datos, features y pipeline vive en `src/`; aquí la importamos para que el
> notebook y el código de producción compartan exactamente el mismo preprocesamiento.
""")

code(r"""
import sys
from pathlib import Path

# Permite importar el paquete src/ estando dentro de notebooks/.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import load_config

pd.set_option("display.max_columns", 30)
sns.set_theme(style="whitegrid")

config = load_config(ROOT / "config.yaml")
df = pd.read_csv(ROOT / config.paths.raw_data)
print("Dimensiones:", df.shape)
df.head(3)
""")

md(r"""
## 1. Exploración de datos (EDA)

Revisamos tamaño, tipos, nulos, la variable objetivo y la cardinalidad de las categóricas.
""")

code(r"""
print("Columnas y tipos:")
print(df.dtypes)
print("\n% de nulos por columna (top):")
print((df.isna().mean() * 100).round(3).sort_values(ascending=False).head(6))
print("\nuid único por fila:", df["uid"].nunique() == len(df))
""")

md(r"""
**Observaciones del esquema**

- ~9.990 filas, 16 columnas, `uid` único por fila (identificador, nunca feature).
- Nulos casi inexistentes (solo `description` con ~0,01%).
- Las columnas numéricas llegan ya como `float`/`int` (el CSV original está sano; una copia
  vía Google Sheets puede corromper los decimales, por eso `src/data.py` incluye un saneo
  defensivo apagado por defecto).
""")

code(r"""
target = config.target
counts = df[target].value_counts()
prop = (df[target].value_counts(normalize=True) * 100).round(2)
summary = pd.DataFrame({"n": counts, "%": prop})
print(summary)

order = ["0-250000", "250000-350000", "350000-450000", "450000-650000", "650000+"]
ax = df[target].value_counts().reindex(order).plot(kind="bar", color="#4C72B0")
ax.set_title("Distribución de priceRange")
ax.set_xlabel("rango"); ax.set_ylabel("n")
plt.xticks(rotation=30, ha="right")
plt.tight_layout(); plt.show()
""")

md(r"""
**La variable objetivo es ordinal y está moderadamente desbalanceada.**

Las 5 clases van de 12,5% (`0-250000`) a 23,6% (`250000-350000`). No hay una clase dominante,
pero el desbalance justifica usar **F1 macro** (promedia por clase, sin que las mayoritarias
tapen a las minoritarias) en vez de accuracy.

Además, las clases tienen un **orden natural** de precio. Confundir `0-250000` con `250000-350000`
(rangos vecinos) es un error más leve que confundirlo con `650000+`. Lo tendremos en cuenta al
evaluar, con una lectura ordinal del error además del F1 macro.
""")

code(r"""
# Cardinalidad de las categóricas y la booleana.
for c in ["city", "homeType", "hasSpa"]:
    print(f"--- {c} ({df[c].nunique()} valores) ---")
    print((df[c].value_counts(normalize=True) * 100).round(2).head(5))
    print()
""")

md(r"""
**Categóricas**

- `city`: **98,98% es "austin"** — prácticamente constante. Aporta poca señal propia; la
  ubicación real la dan `latitude`/`longitude`. La colapsamos a `austin` / `other`.
- `homeType`: ~94% "Single Family"; el resto son categorías pequeñas. Útil pero sesgada.
- `hasSpa`: booleana, ~8% True.

Decisión: **`description` (texto) queda fuera** de esta primera versión por complejidad y
reproducibilidad (TF-IDF/embeddings añaden dependencias y riesgo de sobreajuste). Es un
supuesto propio, no una exigencia del enunciado; queda anotado como próximo paso.
""")

code(r"""
# Señal geográfica: lat/long vs. rango de precio.
fig, ax = plt.subplots(figsize=(6, 5))
palette = sns.color_palette("viridis", 5)
for i, cls in enumerate(order):
    sub = df[df[target] == cls]
    ax.scatter(sub["longitude"], sub["latitude"], s=6, alpha=0.4, color=palette[i], label=cls)
ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
ax.set_title("Ubicación coloreada por rango de precio")
ax.legend(markerscale=2, fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
El mapa muestra zonas de precio: la geografía separa rangos, lo que confirma que `latitude`/
`longitude` son de los predictores más fuertes.
""")

md(r"""
## 2. Enfoque de modelado (decisiones y justificación)

| Decisión | Elección | Por qué |
|---|---|---|
| Tipo de problema | Clasificación multiclase (5 clases) | `priceRange` es un rango, no un número |
| Validación | StratifiedKFold(5) | No hay columna de fecha; estratificar preserva el balance de clases por fold |
| Métrica principal | F1 macro | Clases desbalanceadas; pondera todas por igual |
| Métrica ordinal | MAE sobre el índice de clase | Penaliza más saltar de clase que confundir vecinas |
| Preprocesamiento | `ColumnTransformer` (impute + OHE con `handle_unknown='ignore'`) | Robusto a nulos y a categorías no vistas en inferencia |
| Serialización | Pipeline completo | Evita training/serving skew |

Comparamos tres modelos de complejidad creciente:
1. **DummyClassifier** (clase más frecuente) — piso de referencia.
2. **Regresión logística** — lineal, baseline razonable.
3. **LightGBM** — gradient boosting sobre árboles, fuerte en tabular mixto.
""")

code(r"""
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import build_preprocessor
from src.pipeline import build_pipeline

X = df[config.feature_columns].copy()
y = df[config.target].copy()

skf = StratifiedKFold(n_splits=config.cv.n_splits, shuffle=True, random_state=config.cv.random_state)

def eval_model(pipe, name):
    scores = cross_val_score(pipe, X, y, cv=skf, scoring="f1_macro", n_jobs=1)
    print(f"{name:20s} F1 macro = {scores.mean():.4f} ± {scores.std():.4f}")
    return scores.mean(), scores.std()

results = {}

# 1. Baseline Dummy
dummy = Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
results["Dummy (most_frequent)"] = eval_model(dummy, "Dummy")

# 2. Regresión logística (con escalado sobre la salida del preprocesador)
logreg = Pipeline([
    ("preprocessor", build_preprocessor(config)),
    ("scaler", StandardScaler(with_mean=False)),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
results["LogisticRegression"] = eval_model(logreg, "LogReg")

# 3. LightGBM (el pipeline de producción)
lgbm = build_pipeline(config)
results["LightGBM"] = eval_model(lgbm, "LightGBM")
""")

code(r"""
res_df = pd.DataFrame(
    [(k, v[0], v[1]) for k, v in results.items()],
    columns=["modelo", "f1_macro_mean", "f1_macro_std"],
).sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)
res_df
""")

md(r"""
**LightGBM gana con claridad.** Supera al baseline Dummy por un margen amplio y a la regresión
logística, confirmando que la relación entre features y rango de precio no es lineal (la
geografía y las interacciones entre atributos pesan). Elegimos **LightGBM** como modelo final.
""")

md(r"""
## 3. Evaluación del modelo elegido

Usamos predicciones **out-of-fold** (cada fila predicha por un modelo que no la vio en
entrenamiento) para una matriz de confusión honesta sobre todo el dataset.
""")

code(r"""
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, f1_score

y_oof = cross_val_predict(build_pipeline(config), X, y, cv=skf, n_jobs=1)

print("F1 macro (out-of-fold):", round(f1_score(y, y_oof, average="macro"), 4))
print("\nReporte de clasificación:\n")
print(classification_report(y, y_oof, labels=order))
""")

code(r"""
cm = confusion_matrix(y, y_oof, labels=order)
cm_norm = cm / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues",
            xticklabels=order, yticklabels=order, cbar_kws={"label": "proporción por fila"})
ax.set_xlabel("predicho"); ax.set_ylabel("real")
ax.set_title("Matriz de confusión (out-of-fold)")
plt.xticks(rotation=30, ha="right"); plt.yticks(rotation=0)
plt.tight_layout(); plt.show()
""")

md(r"""
### Lectura ordinal del error

Como las clases están ordenadas, medimos cuánto se aleja la predicción del rango real en
número de "saltos" de clase. Un MAE ordinal cercano a 0 significa que, cuando el modelo se
equivoca, casi siempre cae en un rango vecino.
""")

code(r"""
idx = {c: i for i, c in enumerate(order)}
y_true_idx = y.map(idx).to_numpy()
y_pred_idx = pd.Series(y_oof).map(idx).to_numpy()

mae_ordinal = np.abs(y_true_idx - y_pred_idx).mean()
exact = (y_true_idx == y_pred_idx).mean()
within_one = (np.abs(y_true_idx - y_pred_idx) <= 1).mean()

print(f"Aciertos exactos            : {exact:.3f}")
print(f"Aciertos ± 1 rango vecino   : {within_one:.3f}")
print(f"MAE sobre índice de clase   : {mae_ordinal:.3f}")
""")

md(r"""
La mayor parte del error se concentra en rangos vecinos: el modelo casi nunca confunde un
inmueble barato con uno caro. Para el caso de negocio (decidir a qué inmuebles dar revisión
humana) esto importa: los errores son "suaves" en la escala de precio.

## 4. Conclusiones

- **Modelo elegido: LightGBM**, con F1 macro out-of-fold reportado arriba, muy por encima del
  baseline. El error es mayoritariamente a rangos vecinos (MAE ordinal bajo).
- El pipeline completo (preprocesamiento + modelo) se serializa en `models/model.joblib` desde
  `src/train.py`, y `src/predict.py` lo reutiliza garantizando el mismo preprocesamiento.
- **Supuestos propios** (no exigidos por el enunciado): tratar el problema con lectura ordinal
  del error y **excluir `description`**.

### Próximos pasos
- Explotar `description` (TF-IDF/embeddings) controlando posible fuga de precio.
- Features geográficas derivadas (clusters de zona, distancia a puntos de interés).
- Modelo ordinal explícito y calibración de probabilidades para priorizar revisión humana por
  incertidumbre.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

out = "notebooks/01_exploration_modeling.ipynb"
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Notebook generado:", out, "con", len(cells), "celdas")
