# Reporte de sustentación — Clasificador de rango de precio

**Prueba técnica · Científico de Datos**
Repositorio: https://github.com/smorenouniandes/price-range-classifier

Este documento resume el problema, el enfoque, la arquitectura de la solución, los resultados
y las decisiones que se deberían defender en la sustentación. Los números provienen del
notebook ejecutado y del artefacto entrenado; son reproducibles con los comandos de la §7.

---

## 1. El problema

Una plataforma inmobiliaria recibe cada semana un lote de inmuebles y necesita estimar su
**rango de precio** para decidir a cuáles dedicar revisión humana detallada y cuáles gestionar
con la estimación. La variable objetivo, `priceRange`, es un conjunto de **5 rangos** de precio,
no un número continuo:

| Rango | Registros | % del total |
|---|---:|---:|
| `0-250000` | 1.247 | 12,5 % |
| `250000-350000` | 2.354 | 23,6 % |
| `350000-450000` | 2.299 | 23,0 % |
| `450000-650000` | 2.273 | 22,8 % |
| `650000+` | 1.817 | 18,2 % |

**Decisión de encuadre:** como el objetivo son rangos, se modela como **clasificación
multiclase** (no regresión). Las clases tienen un **orden natural** de precio, hecho que se
aprovecha al evaluar (ver §5).

Dataset: 9.990 filas, 16 columnas, `uid` único por fila. Nulos prácticamente inexistentes
(solo `description`, ~0,01 %).

---

## 2. Enfoque y decisiones de modelado

| Decisión | Elección | Justificación |
|---|---|---|
| Tipo de problema | Clasificación multiclase (5 clases) | `priceRange` es un rango, no un número |
| Modelo final | **LightGBM** | Gradient boosting fuerte en tabular mixto; captura no linealidades e interacciones (geografía) |
| Validación | **StratifiedKFold(5)** | No hay columna de fecha; estratificar preserva el balance de clases en cada fold |
| Métrica principal | **F1 macro** | Clases moderadamente desbalanceadas; promedia por clase sin que las mayoritarias tapen a las minoritarias |
| Métrica ordinal | **MAE sobre índice de clase** + aciertos ±1 | Confundir rangos vecinos pesa menos que saltar dos; refleja el impacto de negocio |
| Preprocesamiento | `ColumnTransformer` (imputación + One-Hot con `handle_unknown='ignore'`) | Robusto a nulos y a categorías no vistas en inferencia |
| `city` | Colapsada a `austin` / `other` | 98,98 % es "austin"; la ubicación real la aportan `latitude`/`longitude` |
| `description` | **Excluida** (supuesto propio) | Complejidad y reproducibilidad (TF-IDF/embeddings añaden dependencias y riesgo); posible fuga de precio |
| Serialización | **Pipeline completo** (preproc + modelo) | Evita training/serving skew: la inferencia reaplica exactamente la transformación del entrenamiento |
| Configuración | Externa en `config.yaml` | Un cambio de comportamiento (columnas, hiperparámetros, rutas) no toca el código |

**Features usadas (13):** 10 numéricas (`latitude`, `longitude`, `garageSpaces`, `yearBuilt`,
`numOfPatioAndPorchFeatures`, `lotSizeSqFt`, `avgSchoolRating`, `MedianStudentsPerTeacher`,
`numOfBathrooms`, `numOfBedrooms`), 2 categóricas (`homeType`, `city`) y 1 booleana (`hasSpa`).
`uid` nunca es feature (solo identificador de salida); `description` queda fuera.

---

## 3. Resultados

### Comparación de modelos (F1 macro, validación cruzada 5-fold)

| Modelo | F1 macro | ± std |
|---|---:|---:|
| Dummy (clase más frecuente) | 0,076 | 0,000 |
| Regresión logística | 0,422 | 0,001 |
| **LightGBM (elegido)** | **0,628** | **0,009** |

LightGBM supera al baseline Dummy por un margen amplio (8×) y a la regresión logística en ~20
puntos, lo que confirma que la relación entre atributos y rango de precio **no es lineal**: la
geografía y las interacciones entre características pesan.

### Desempeño por clase (predicciones out-of-fold sobre las 9.990 filas)

| Clase | Precisión | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| `0-250000` | 0,69 | 0,52 | 0,59 | 1.247 |
| `250000-350000` | 0,59 | 0,62 | 0,61 | 2.354 |
| `350000-450000` | 0,52 | 0,54 | 0,53 | 2.299 |
| `450000-650000` | 0,60 | 0,64 | 0,62 | 2.273 |
| `650000+` | 0,79 | 0,79 | 0,79 | 1.817 |
| **macro avg** | **0,64** | **0,62** | **0,63** | 9.990 |

Lectura: los extremos (`650000+`) se predicen mejor (F1 0,79); las clases centrales
(`350000-450000`) son las más difíciles, porque es donde más se solapan rangos vecinos.

### Lectura ordinal del error

| Métrica | Valor |
|---|---:|
| Aciertos exactos | 0,624 |
| **Aciertos dentro de ±1 rango vecino** | **0,947** |
| MAE sobre índice de clase | 0,440 |

**Este es el resultado clave para el negocio:** aunque el acierto exacto es 62 %, el **94,7 %**
de las predicciones cae en el rango correcto o en uno vecino. El modelo casi nunca confunde un
inmueble barato con uno caro; sus errores son "suaves" en la escala de precio, que es
justamente lo que importa para decidir a qué inmuebles dar revisión humana.

---

## 4. Arquitectura de la solución (Parte 1 — repositorio)

```
.
├── notebooks/01_exploration_modeling.ipynb   Fase 1: EDA, experimentación, evaluación
├── src/                                       Fase 2: código del sistema
│   ├── config.py      carga y valida config.yaml (falla temprano si es incoherente)
│   ├── data.py        load_raw · validate_schema · sanitize_numeric_thousands (defensivo)
│   ├── features.py    build_preprocessor → ColumnTransformer desde la config
│   ├── pipeline.py    build_pipeline → Pipeline(preprocesador + LightGBM)
│   ├── train.py       CLI de entrenamiento (CV, fit final, serialización)
│   └── predict.py     CLI de inferencia (valida esquema, predice, escribe uid + clase)
├── models/model.joblib   artefacto: pipeline + clases + snapshot de config + versiones
├── tests/                pruebas unitarias (13, todas verdes)
├── docs/architecture.pdf diagrama del sistema en batch (Parte 2)
├── config.yaml           contrato de columnas, hiperparámetros y rutas
└── pyproject.toml / uv.lock   entorno reproducible con uv
```

**Principios de diseño defendibles en code review:**
- **Pipeline serializado completo** → no hay training/serving skew.
- **Configuración separada del código** → cambiar comportamiento = editar `config.yaml`.
- **Validación de esquema con mensajes claros** → si falta una columna en inferencia, falla
  nombrándola.
- **Robustez en inferencia** → `handle_unknown='ignore'` evita que una categoría nueva rompa.
- **Tests por módulo** → carga/validación de datos, features (sin nulos, categoría no vista),
  inferencia (contrato de salida, filas iguales, falla por columna faltante).

**Contrato de inferencia** (verificado end-to-end):
```bash
python -m src.predict --input <csv_sin_priceRange> --output <salida.csv>
```
Entrada: mismo esquema que `challenge_train.csv` sin `priceRange`.
Salida: CSV con `uid` + `priceRange` (clase predicha), mismo número de filas que la entrada.

---

## 5. Arquitectura del sistema en producción (Parte 2 — diagrama batch)

Diagrama de una página en `docs/architecture.pdf`. Responde la pregunta eje de la prueba:
**¿cómo sabríamos, semanas después, si el modelo sigue sirviendo?**

**Flujo semanal:** lote de inmuebles → validación de datos y detección de drift de features →
job de inferencia batch (modelo versionado) → **tabla de predicciones particionada por fecha de
lote** (eficiente de consultar para BI, análisis y negocio).

**Loop de verdad diferida** (el reto de fondo: el precio real llega con semanas de rezago):
1. Cada predicción se guarda con `uid`, fecha de lote y versión del modelo.
2. Semanas después, al formalizarse la venta, llega el **precio real**.
3. Un **job de reconciliación** une predicción ↔ real por `uid`.
4. **Monitoreo en dos tiempos:**
   - *Drift de features* inmediato (sin label) → alerta temprana.
   - *Desempeño real* (F1 macro) cuando llega el label → señal real de degradación.
5. Un umbral de degradación dispara **reentrenamiento** → registro de modelos versionado.

**Supuestos del diagrama:** ~miles de inmuebles por semana, frecuencia semanal, consumidores
BI/análisis/negocio, rezago del label de semanas.

---

## 6. Limitaciones y próximos pasos

**Limitaciones:**
- Sin columna temporal → no se validó con split temporal; se usó `StratifiedKFold`. En
  producción las predicciones son sobre lotes futuros (el diagrama de la Parte 2 cubre el
  monitoreo).
- `city` casi constante → poca señal propia.
- `description` sin explotar → señal de texto desaprovechada y posible fuga de precio.
- LightGBM requiere OpenMP (`libomp`) en macOS.

**Próximos pasos:**
- Explotar `description` con TF-IDF/embeddings controlando la fuga.
- Features geográficas derivadas (clusters de zona, distancia a puntos de interés).
- Modelo ordinal explícito que penalice saltos de clase grandes.
- Calibración de probabilidades para priorizar la revisión humana por incertidumbre.

---

## 7. Reproducibilidad

Entorno (verificado en entorno limpio): **Python 3.12**, gestor **uv**.
Versiones del artefacto entrenado: scikit-learn 1.10.0 · LightGBM 4.7.0 · pandas 3.1.2 ·
numpy 2.6.0.

```bash
uv sync --extra dev                      # crea el entorno desde uv.lock
# colocar challenge_train.csv en data/
uv run python -m src.train   --data data/challenge_train.csv --out models/model.joblib
uv run python -m src.predict --input data/nuevos.csv --output predicciones.csv
uv run python -m pytest -q               # 13 tests
```

El smoke test en un clon limpio reproduce el mismo F1 macro (0,628), confirmando determinismo
(`random_state` fijo en modelo y CV).

---

## 8. Declaración de uso de IA generativa

- **Herramienta:** Kiro (asistente de IA).
- **Tipo de uso:** ayuda conceptual, EDA inicial, diseño de la solución, generación de código
  y boilerplate, y revisión.
- **Flujo:** se analizó el enunciado y el dato, se acordó el enfoque, se implementó por tareas
  con verificación (cada módulo con su prueba), se entrenó y evaluó el modelo, y se redactaron
  la documentación y el diagrama. Las decisiones de modelado y los supuestos se revisaron
  manualmente.
