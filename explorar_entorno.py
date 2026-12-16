"""Paso 1: explorar el entorno Assault y medir los baselines.

Qué hace:
  1. Describe el entorno original y el preprocesado (para la formulación del MDP).
  2. Mide el agente ALEATORIO con varias semillas  -> baseline principal.
  3. Mide políticas de "siempre la misma acción"   -> baseline muy básico.
  4. Guarda los resultados en resultados/baseline_*.csv y un resumen JSON.

Uso:  python explorar_entorno.py
"""
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml

from entorno import crear_entorno

# ---------------------------------------------------------------- configuración
with open("config/config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
cfg_env = config["entorno"]
cfg_exp = config["exploracion"]

carpeta = Path("resultados")
carpeta.mkdir(exist_ok=True)


def jugar_episodio(env, elegir_accion, seed):
    """Juega un episodio completo y devuelve sus estadísticas.

    elegir_accion es una función sin argumentos que devuelve la acción.
    """
    obs, info = env.reset(seed=seed)
    retorno, pasos = 0.0, 0
    recompensas_distintas = set()
    terminado = truncado = False
    while not (terminado or truncado):
        obs, r, terminado, truncado, info = env.step(elegir_accion())
        retorno += r
        pasos += 1
        recompensas_distintas.add(r)
    return {"retorno": retorno, "pasos": pasos, "truncado": truncado,
            "recompensas": recompensas_distintas}


# ------------------------------------------------- 1. descripción del entorno
print("=" * 60)
print("1. DESCRIPCIÓN DEL ENTORNO")
print("=" * 60)

# Entorno original, sin preprocesar
env_original = gym.make(cfg_env["id"])
print("Entorno:", cfg_env["id"])
print("Observación original:", env_original.observation_space.shape,
      env_original.observation_space.dtype, "(alto, ancho, RGB)")
print("Nº de acciones:", env_original.action_space.n)
for i, nombre in enumerate(env_original.unwrapped.get_action_meanings()):
    print(f"   {i}: {nombre}")
_, info = env_original.reset(seed=0)
print("Vidas al empezar:", info["lives"])
print("Límite de la partida (truncamiento):",
      env_original.spec.max_episode_steps, "pasos de gym /",
      env_original.unwrapped.ale.getInt("max_num_frames_per_episode"), "fotogramas")
env_original.close()

# Entorno preprocesado (el que verá el agente)
env = crear_entorno(cfg_env)
obs, info = env.reset(seed=0)
print("\nObservación preprocesada:", obs.shape, obs.dtype,
      f"(rango {obs.min()}-{obs.max()})")
print("  = 4 imágenes apiladas de 84x84 en escala de grises")

# ------------------------------------------------ 2. agente aleatorio (baseline)
print("\n" + "=" * 60)
print("2. AGENTE ALEATORIO")
print("=" * 60)

filas = []
todas_recompensas = set()
inicio = time.time()
for semilla in cfg_exp["semillas"]:
    env.action_space.seed(semilla)          # fija también la aleatoriedad del agente
    for ep in range(cfg_exp["episodios_por_semilla"]):
        # semilla distinta en cada episodio, pero reproducible
        res = jugar_episodio(env, env.action_space.sample, seed=semilla * 1000 + ep)
        todas_recompensas |= res.pop("recompensas")
        filas.append({"semilla": semilla, "episodio": ep, **res})
    ultimos = [f["retorno"] for f in filas if f["semilla"] == semilla]
    print(f"semilla {semilla}: retorno medio {np.mean(ultimos):7.1f}")
tiempo = time.time() - inicio

df_aleatorio = pd.DataFrame(filas)
df_aleatorio.to_csv(carpeta / "baseline_aleatorio.csv", index=False)

total_pasos = df_aleatorio["pasos"].sum()
print(f"\nTOTAL ({len(df_aleatorio)} episodios): "
      f"{df_aleatorio['retorno'].mean():.1f} ± {df_aleatorio['retorno'].std():.1f}")
print(f"Pasos por episodio: {df_aleatorio['pasos'].mean():.0f} de media")
print(f"Episodios truncados: {df_aleatorio['truncado'].sum()}")
print("Valores de recompensa vistos en un paso:", sorted(todas_recompensas))
print(f"Velocidad: {total_pasos / tiempo:.0f} pasos/s (con preprocesado)")

# --------------------------------- 3. baseline básico: siempre la misma acción
print("\n" + "=" * 60)
print("3. POLÍTICAS DE ACCIÓN FIJA")
print("=" * 60)

nombres = env.unwrapped.get_action_meanings()
filas = []
for accion, nombre in enumerate(nombres):
    for ep in range(cfg_exp["episodios_accion_fija"]):
        res = jugar_episodio(env, lambda: accion, seed=ep)
        res.pop("recompensas")
        filas.append({"accion": nombre, "episodio": ep, **res})
    rets = [f["retorno"] for f in filas if f["accion"] == nombre]
    print(f"siempre {nombre:10s}: retorno medio {np.mean(rets):7.1f}")
env.close()

df_fija = pd.DataFrame(filas)
df_fija.to_csv(carpeta / "baseline_accion_fija.csv", index=False)

# ------------------------------------------------------------- 4. resumen JSON
medias_fija = df_fija.groupby("accion")["retorno"].mean()
resumen = {
    "aleatorio": {
        "episodios": len(df_aleatorio),
        "retorno_medio": float(df_aleatorio["retorno"].mean()),
        "retorno_std": float(df_aleatorio["retorno"].std()),
        "pasos_medios": float(df_aleatorio["pasos"].mean()),
    },
    "mejor_accion_fija": {
        "accion": medias_fija.idxmax(),
        "retorno_medio": float(medias_fija.max()),
    },
    "pasos_por_segundo": float(total_pasos / tiempo),
}
with open(carpeta / "baseline_resumen.json", "w", encoding="utf-8") as f:
    json.dump(resumen, f, indent=2, ensure_ascii=False)
print("\nResultados guardados en la carpeta 'resultados/'")
