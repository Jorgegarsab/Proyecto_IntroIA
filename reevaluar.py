"""Comprobación adicional: vuelve a evaluar los modelos ya entrenados (ε = 0) con
50 partidas nuevas por modelo, para ver si las diferencias de la evaluación
final (10 partidas) se mantienen. No entrena nada.

Uso:        python reevaluar.py   (unos minutos)
Resultado:  resultados/reevaluacion.csv  (una fila por partida)
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch
import yaml

from dqn import DISPOSITIVO, RedQ, elegir_accion
from entorno import crear_entorno

EPISODIOS = 50
SEMILLA_BASE = 30000   # distinta de las usadas en el entrenamiento y la evaluación final
CARPETAS = {"DQN": "resultados/final/dqn", "Double DQN": "resultados/final/ddqn",
            "DQN (config. por defecto)": "resultados/validacion/dqn_defecto"}


def jugar(tarea):
    """Juega EPISODIOS partidas con un modelo. Todos los modelos usan las mismas semillas."""
    metodo, carpeta, semilla, cfg_env = tarea
    env = crear_entorno(cfg_env)
    n_acciones = env.action_space.n
    red = RedQ(n_acciones).to(DISPOSITIVO)
    red.load_state_dict(torch.load(f"{carpeta}/modelo_s{semilla}.pt", map_location=DISPOSITIVO))
    filas = []
    for ep in range(EPISODIOS):
        s, _ = env.reset(seed=SEMILLA_BASE + ep)
        retorno, fin = 0.0, False
        while not fin:
            s, r, terminado, truncado, _ = env.step(elegir_accion(red, s, 0.0, n_acciones))
            retorno += r
            fin = terminado or truncado
        filas.append({"metodo": metodo, "semilla": semilla, "episodio": ep, "retorno": retorno})
    return filas


if __name__ == "__main__":
    with open("config/config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    tareas = [(m, c, s, config["entorno"]) for m, c in CARPETAS.items()
              for s in config["final"]["semillas"]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        datos = pd.DataFrame([fila for filas in pool.map(jugar, tareas) for fila in filas])
    datos.to_csv("resultados/reevaluacion.csv", index=False)
    print(datos.groupby(["metodo", "semilla"])["retorno"].agg(["mean", "std", "max"]).round(1))
    print(datos.groupby("metodo")["retorno"].agg(["mean", "std", "max"]).round(1))
