"""Genera docs/architecture.pdf: diagrama de 1 página del sistema en batch (Parte 2)."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

fig, ax = plt.subplots(figsize=(11.69, 8.27))  # A4 apaisado
ax.set_xlim(0, 100)
ax.set_ylim(0, 72)
ax.axis("off")

C_IN = "#DCE9F7"
C_PROC = "#CDE8D5"
C_STORE = "#FBE6C2"
C_MON = "#F7D4D4"
C_EDGE = "#4A4A4A"


def box(x, y, w, h, text, color, fontsize=9, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
            linewidth=1.2, edgecolor=C_EDGE, facecolor=color,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fontsize, weight="bold" if bold else "normal", wrap=True,
    )
    return (x, y, w, h)


def arrow(p1, p2, text="", color=C_EDGE, style="-|>", dashed=False, offset=(0, 0), fs=7.5):
    ax.add_patch(
        FancyArrowPatch(
            p1, p2, arrowstyle=style, mutation_scale=14, linewidth=1.4,
            color=color, linestyle="--" if dashed else "-",
            connectionstyle="arc3,rad=0",
        )
    )
    if text:
        mx, my = (p1[0] + p2[0]) / 2 + offset[0], (p1[1] + p2[1]) / 2 + offset[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=fs,
                color="#333", style="italic")


# Título y pregunta eje
ax.text(50, 70, "Sistema de ML en producción (batch) — Clasificador de rango de precio",
        ha="center", fontsize=14, weight="bold")
ax.text(50, 67, "Pregunta eje: ¿cómo sabemos, semanas después, si el modelo sigue sirviendo?",
        ha="center", fontsize=10.5, style="italic", color="#8B0000")

# --- Fila 1: flujo de inferencia semanal ---
b_batch = box(2, 54, 16, 8, "Lote semanal\n(inmuebles nuevos /\nactualizados)", C_IN, bold=True)
b_val = box(22, 54, 15, 8, "Validación de datos\n+ detección de drift\nde features", C_PROC)
b_infer = box(41, 54, 16, 8, "Job de inferencia\nbatch\n(modelo versionado)", C_PROC, bold=True)
b_pred = box(61, 53.5, 17, 9,
             "Tabla de predicciones\n(particionada por\nfecha de lote)\nuid · clase · versión",
             C_STORE, bold=True)
b_cons = box(82, 54, 16, 8, "Consumidores:\nBI · análisis\n· negocio", C_IN)

arrow((18, 58), (22, 58))
arrow((37, 58), (41, 58))
arrow((57, 58), (61, 58))
arrow((78, 58), (82, 58))

# --- Registro de modelos ---
b_reg = box(41, 41, 16, 7, "Registro de modelos\n(versionado + metadata)", C_STORE)
arrow((49, 48), (49, 54), text="", dashed=True)
ax.text(58.5, 51, "modelo activo", fontsize=7, style="italic", color="#333")

# --- Fila 2: loop de ground truth diferido ---
ax.text(50, 36.5, "Loop de verdad diferida (el precio real llega semanas después)",
        ha="center", fontsize=11, weight="bold", color="#8B0000")

b_sale = box(61, 27, 17, 7, "Venta formalizada\n→ precio real\n(rezago de semanas)", C_IN)
b_recon = box(41, 27, 16, 7, "Job de reconciliación\npredicción ↔ real\n(join por uid)", C_PROC, bold=True)
b_truth = box(61, 16, 17, 7, "Tabla de verdad\n(uid · real · fecha)", C_STORE)

# predicciones -> se almacenan; semanas después llega el precio real
arrow((69.5, 53.5), (69.5, 34), text="se guarda cada\npredicción", dashed=True, offset=(9.5, 0))
arrow((69.5, 27), (69.5, 23), text="")
arrow((61, 19.5), (57, 19.5), text="")
arrow((49, 23), (49, 27), text="", style="-|>")
ax.text(52.5, 25, "une real", fontsize=7, style="italic")
arrow((61, 29), (57, 29), text="precio real\npor uid", offset=(0, 2))

# --- Monitoreo en dos tiempos ---
b_mon1 = box(20, 27, 18, 7,
             "Monitoreo inmediato:\nDRIFT de features\n(sin label → alerta temprana)", C_MON, bold=True)
b_mon2 = box(20, 16, 18, 7,
             "Monitoreo diferido:\nDESEMPEÑO real\n(F1 macro cuando llega el label)", C_MON, bold=True)

arrow((29.5, 54), (29, 34), text="", dashed=True)
ax.text(17, 44, "features del lote", fontsize=7, style="italic", rotation=90, color="#333")
arrow((41, 29.5), (38, 29.5), text="")
arrow((49, 16), (38, 19.5), text="métrica real", offset=(0, 1.2))

# --- Reentrenamiento ---
b_retrain = box(20, 5, 18, 7, "Umbral de degradación\n→ reentrenamiento", C_PROC, bold=True)
arrow((29, 16), (29, 12), text="si cae el desempeño\no hay drift sostenido", offset=(13, 0), fs=7)
arrow((38, 8.5), (49, 8.5))
arrow((49, 8.5), (49, 41), text="", dashed=True, style="-|>")
ax.text(50.5, 24, "publica nueva\nversión", fontsize=7, style="italic", color="#333")

# --- Supuestos ---
ax.add_patch(FancyBboxPatch((82, 5), 16, 18, boxstyle="round,pad=0.3,rounding_size=0.8",
             linewidth=1.0, edgecolor=C_EDGE, facecolor="#F0F0F0"))
ax.text(90, 21, "Supuestos", ha="center", fontsize=9, weight="bold")
ax.text(90, 13.5,
        "• Volumen: ~miles de\n  inmuebles / semana\n• Frecuencia: semanal\n"
        "• Label real: rezago\n  de semanas\n• Consumidores: BI,\n  análisis, negocio",
        ha="center", va="center", fontsize=7.3)

# --- Leyenda ---
legend_items = [
    ("Entrada / consumo", C_IN),
    ("Cómputo / job", C_PROC),
    ("Almacenamiento", C_STORE),
    ("Monitoreo", C_MON),
]
handles = [Line2D([0], [0], marker="s", color="w", markerfacecolor=c,
                  markeredgecolor=C_EDGE, markersize=11, label=l) for l, c in legend_items]
solid = Line2D([0], [0], color=C_EDGE, lw=1.4, label="flujo de datos")
dashed = Line2D([0], [0], color=C_EDGE, lw=1.4, ls="--", label="control / verdad diferida")
ax.legend(handles=handles + [solid, dashed], loc="lower left",
          bbox_to_anchor=(0.005, 0.005), fontsize=7.5, ncol=3, frameon=True)

plt.tight_layout()
fig.savefig("docs/architecture.pdf", format="pdf", bbox_inches="tight")
print("Diagrama generado: docs/architecture.pdf")
