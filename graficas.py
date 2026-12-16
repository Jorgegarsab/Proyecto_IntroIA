"""Paso 5: figuras y tabla final a partir de los CSV/JSON de resultados/.

Genera en figuras/:
  curvas_aprendizaje.png  - DQN, Double DQN y baselines en el mismo gráfico
  barrido.png             - retorno final para cada valor de los 2 hiperparámetros
  valores_q.png           - Q medio estimado durante el entrenamiento (sobrestimación)
y en resultados/:
  tabla_final.csv y tabla_final.tex - métricas de evaluación de cada método

Uso:  python graficas.py   (no entrena nada, tarda unos segundos)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

with open("config/config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
SEMILLAS = config["final"]["semillas"]
METODOS = {"dqn": "DQN", "ddqn": "Double DQN"}
COLORES = {"dqn": "#257de0", "ddqn": "#f47230"}   # azul y naranja (aptos para daltonismo)
GRIS = "#6b6b6b"
UMBRAL = 600   # retorno para medir la eficiencia de muestras (~2,4 veces el aleatorio)

Path("figuras").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6})

# ------------------------------------------------------------ baselines
aleatorio = pd.read_csv("resultados/baseline_aleatorio.csv")["retorno"]
fija = pd.read_csv("resultados/baseline_accion_fija.csv")
siempre_up = fija.loc[fija["accion"] == "UP", "retorno"]


def dibujar_baselines(ax):
    ax.axhline(aleatorio.mean(), color=GRIS, ls="--", lw=1.2,
               label=f"Aleatorio ({aleatorio.mean():.0f})")
    ax.axhline(siempre_up.mean(), color=GRIS, ls=":", lw=1.5,
               label=f'Siempre "UP" ({siempre_up.mean():.0f})')


def cargar(metodo, tipo):
    """Lista con un DataFrame por semilla (tipo = 'historial' o 'evaluaciones')."""
    return [pd.read_csv(f"resultados/final/{metodo}/{tipo}_s{s}.csv") for s in SEMILLAS]


# ======================================================== 1. curvas de aprendizaje
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
rejilla = np.arange(25_000, 1_000_001, 10_000)     # pasos donde se compara
for m, nombre in METODOS.items():
    # (a) entrenamiento: media móvil de 20 episodios, llevada a la misma rejilla de pasos
    curvas = []
    for h in cargar(m, "historial"):
        suave = h["retorno"].rolling(20, min_periods=1).mean()
        curvas.append(np.interp(rejilla, h["paso"], suave))
    curvas = np.array(curvas)
    media, std = curvas.mean(axis=0), curvas.std(axis=0)
    ax1.plot(rejilla, media, color=COLORES[m], lw=2, label=f"{nombre} (media de {len(SEMILLAS)} semillas)")
    ax1.fill_between(rejilla, media - std, media + std, color=COLORES[m], alpha=0.2, lw=0)

    # (b) evaluación con ε = 0 cada 50 000 pasos
    evals = cargar(m, "evaluaciones")
    pasos = evals[0]["paso"]
    valores = np.array([e["retorno_medio"] for e in evals])
    media, std = valores.mean(axis=0), valores.std(axis=0)
    ax2.plot(pasos, media, color=COLORES[m], lw=2, marker="o", ms=4, label=nombre)
    ax2.fill_between(pasos, media - std, media + std, color=COLORES[m], alpha=0.2, lw=0)

for ax, titulo in [(ax1, "(a) Durante el entrenamiento (política ε-voraz)"),
                   (ax2, "(b) Evaluación con ε = 0 (5 episodios cada 50 000 pasos)")]:
    dibujar_baselines(ax)
    ax.set_title(titulo, loc="left", fontsize=10)
    ax.set_xlabel("Pasos del agente (millones)")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:.2f}".rstrip("0").rstrip("."))
ax1.set_ylabel("Retorno por episodio (puntos)")
ax1.legend(loc="lower right", fontsize=8, frameon=False)
fig.suptitle(f"Curvas de aprendizaje en Assault · media ± desviación típica entre {len(SEMILLAS)} semillas",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig("figuras/curvas_aprendizaje.png", dpi=200)
plt.close(fig)

# ======================================================== 2. barrido de hiperparámetros
barrido = pd.read_csv("resultados/barrido/resumen_barrido.csv")
elegidos = config["final"]["hiperparametros_elegidos"]
etiquetas = {"lr": "Tasa de aprendizaje (lr)",
             "actualizar_objetivo_cada": "Pasos entre copias de la red objetivo"}
fig, ejes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (param, etiqueta) in zip(ejes, etiquetas.items()):
    d = barrido[barrido["parametro"] == param].sort_values("valor")
    ax.errorbar(d["valor"], d["retorno_final_medio"], yerr=d["retorno_final_std"],
                color=COLORES["dqn"], lw=2, marker="o", ms=6, capsize=4, label="DQN (1 semilla)")
    elegido = d[np.isclose(d["valor"], elegidos[param])]
    ax.plot(elegido["valor"], elegido["retorno_final_medio"], "o", ms=13, mfc="none",
            mec="black", mew=1.5, label="Valor elegido")
    dibujar_baselines(ax)
    ax.set_xscale("log")
    ax.set_xticks(d["valor"])
    ax.set_xticklabels([f"{v:g}" for v in d["valor"]])
    ax.minorticks_off()
    ax.set_xlabel(etiqueta + " · escala log")
ejes[0].set_ylabel("Retorno de evaluación final, ε = 0 (puntos)")
fig.suptitle("Barrido de hiperparámetros (uno a uno, 250 000 pasos) · media ± desv. típica de 10 episodios",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 1))     # deja hueco abajo para la leyenda
fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
           fontsize=9, frameon=False)
fig.savefig("figuras/barrido.png", dpi=200)
plt.close(fig)

# ======================================================== 3. valores Q (sobrestimación)
fig, ax = plt.subplots(figsize=(6.5, 4))
for m, nombre in METODOS.items():
    curvas = []
    for h in cargar(m, "historial"):
        h = h.dropna(subset=["q_media"])
        curvas.append(np.interp(rejilla, h["paso"], h["q_media"].rolling(20, min_periods=1).mean()))
    curvas = np.array(curvas)
    media, std = curvas.mean(axis=0), curvas.std(axis=0)
    ax.plot(rejilla, media, color=COLORES[m], lw=2, label=nombre)
    ax.fill_between(rejilla, media - std, media + std, color=COLORES[m], alpha=0.2, lw=0)
    ax.annotate(nombre, (rejilla[-1], media[-1]), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=9)
ax.set_xlabel("Pasos del agente (millones)")
ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:.2f}".rstrip("0").rstrip("."))
ax.set_ylabel("Q(s, a) medio estimado en el lote")
ax.set_title(f"Valores Q estimados durante el entrenamiento ({len(SEMILLAS)} semillas)",
             loc="left", fontsize=11)
# sin leyenda: cada curva lleva su nombre al final
fig.tight_layout()
fig.savefig("figuras/valores_q.png", dpi=200)
plt.close(fig)

# ======================================================== 4. tabla final de métricas
filas = [{"Método": "Aleatorio", "Retorno medio": aleatorio.mean(), "Desv. típica": aleatorio.std(),
          "Desv. entre semillas": np.nan, "Mejor episodio": aleatorio.max(),
          "Pasos hasta umbral": np.nan, "Minutos por ejecución": np.nan, "Episodios": len(aleatorio)},
         {"Método": 'Siempre "UP"', "Retorno medio": siempre_up.mean(), "Desv. típica": siempre_up.std(),
          "Desv. entre semillas": np.nan, "Mejor episodio": siempre_up.max(),
          "Pasos hasta umbral": np.nan, "Minutos por ejecución": np.nan, "Episodios": len(siempre_up)}]
for m, nombre in METODOS.items():
    finales = [json.load(open(f"resultados/final/{m}/final_s{s}.json", encoding="utf-8"))
               for s in SEMILLAS]
    todos = np.concatenate([f["retornos_eval_final"] for f in finales])   # 10 episodios x semilla
    medias_semilla = [f["retorno_medio"] for f in finales]
    # eficiencia de muestras: primer paso en que la evaluación intermedia llega al umbral
    pasos_umbral = []
    for e in cargar(m, "evaluaciones"):
        llega = e[e["retorno_medio"] >= UMBRAL]
        pasos_umbral.append(llega["paso"].iloc[0] if len(llega) else np.nan)
    filas.append({"Método": nombre, "Retorno medio": todos.mean(), "Desv. típica": todos.std(),
                  "Desv. entre semillas": np.std(medias_semilla), "Mejor episodio": todos.max(),
                  "Pasos hasta umbral": np.nanmean(pasos_umbral),
                  "Minutos por ejecución": np.mean([f["minutos_entrenamiento"] for f in finales]),
                  "Episodios": len(todos)})
tabla = pd.DataFrame(filas)
tabla.to_csv("resultados/tabla_final.csv", index=False)
tabla.to_latex("resultados/tabla_final.tex", index=False, float_format="%.0f", na_rep="--")
print(tabla.round(1).to_string(index=False))
print(f"\n(Pasos hasta umbral: primer paso con evaluación con epsilon=0 >= {UMBRAL} puntos, media de semillas)")
print("Figuras guardadas en figuras/")
