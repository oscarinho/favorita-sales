"""Genera el hero chart de favorita-sales para publicacion (LinkedIn / og:image).

La historia en una imagen: un slopegraph CV -> Produccion. El modelo con leak (A)
arranca ARRIBA (mejor RMSLE en CV) y se hunde por debajo del modelo honesto (B) en
produccion. El cruce = la inversion de seleccion. Eje y invertido: mas arriba = mejor.

    python scripts/make_hero_chart.py   ->   assets/hero_leak_inversion.png  (1200x627)
"""
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "hero_leak_inversion.png"

BG    = "#1a1d22"
GOLD  = "#C8923A"   # A: la feature con leak (la trampa)
CYAN  = "#5BC0EB"   # B: el modelo honesto
MIST  = "#B0B4B8"
MUTED = "#606468"
GRID  = "#2c3036"

# Numeros del notebook ejecutado (grano tienda-dia, LightGBM)
A_CV, A_PROD = 0.1275, 0.1872     # leak: brag -> realidad
B_CV, B_PROD = 0.1528, 0.1528     # honesto: igual en ambos (nunca usa la feature ausente)

fig, ax = plt.subplots(figsize=(12, 6.27), facecolor=BG, dpi=100)
ax.set_facecolor(BG)

x0, x1 = 0.0, 1.0
ax.plot([x0, x1], [A_CV, A_PROD], color=GOLD, lw=3.2, marker="o", ms=11,
        mfc=GOLD, mec=BG, mew=2, zorder=3)
ax.plot([x0, x1], [B_CV, B_PROD], color=CYAN, lw=3.2, marker="o", ms=11,
        mfc=CYAN, mec=BG, mew=2, zorder=3)

# columnas
for x, lab in [(x0, "CROSS-VALIDATION"), (x1, "PRODUCTION")]:
    ax.axvline(x, color=GRID, lw=1, zorder=0)
    ax.text(x, 0.1155, lab, color=MIST, fontsize=12.5, family="monospace",
            weight="bold", ha="center")
ax.text(x1, 0.1185, "(transactions hidden — as in test)", color=MUTED,
        fontsize=9.5, family="monospace", ha="center")

# etiquetas de puntos
ax.text(x0 - 0.04, A_CV, f"A · leaky   {A_CV:.4f}", color=GOLD, fontsize=12,
        family="monospace", ha="right", va="center", weight="bold")
ax.text(x0 - 0.04, B_CV, f"B · honest  {B_CV:.4f}", color=CYAN, fontsize=12,
        family="monospace", ha="right", va="center", weight="bold")
ax.text(x1 + 0.04, A_PROD, f"{A_PROD:.4f}   collapses", color=GOLD, fontsize=12,
        family="monospace", ha="left", va="center", weight="bold")
ax.text(x1 + 0.04, B_PROD, f"{B_PROD:.4f}   wins", color=CYAN, fontsize=12,
        family="monospace", ha="left", va="center", weight="bold")

# anotaciones de la trampa
ax.text(x0 + 0.07, A_CV - 0.0020, "you pick this — it looks best", color=GOLD,
        fontsize=10.5, family="monospace", va="top")
ax.text(0.5, 0.1380, "the lines cross = selection inversion", color=MIST,
        fontsize=10.5, family="monospace", ha="center", va="center", style="italic")

# eje y invertido (arriba = mejor RMSLE)
ax.set_ylim(0.196, 0.1135)
ax.set_xlim(-0.34, 1.30)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)

# titulo / headline
fig.text(0.045, 0.945, "The feature that wins your CV makes you ship the worse model",
         color="#FFFFFF", fontsize=18, family="monospace", weight="bold", va="top")
fig.text(0.045, 0.885,
         "`transactions` tops feature importance — but doesn't exist at forecast time.",
         color=MIST, fontsize=11.5, family="monospace", va="top")
fig.text(0.045, 0.835,
         "Trust the CV → ship A → pay +0.060 RMSLE (+47%) in production, for free.",
         color=MIST, fontsize=11.5, family="monospace", va="top")

fig.text(0.045, 0.045, "Kaggle Store Sales · Favorita · CRISP-ML(Q) · RMSLE · store×day, LightGBM",
         color=MUTED, fontsize=9.5, family="monospace")
fig.text(0.955, 0.045, "oscarponce.com", color=MUTED, fontsize=10,
         family="monospace", ha="right", style="italic")

OUT.parent.mkdir(parents=True, exist_ok=True)
plt.subplots_adjust(left=0.20, right=0.86, top=0.78, bottom=0.12)
plt.savefig(OUT, dpi=100, facecolor=BG)
print(f"→ {OUT.relative_to(ROOT)}  ({fig.get_size_inches()[0]*100:.0f}x{fig.get_size_inches()[1]*100:.0f})")
