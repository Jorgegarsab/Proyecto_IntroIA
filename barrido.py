"""Paso 3: barrido de hiperparámetros (uno a uno).

Para cada hiperparámetro de config.yaml -> barrido.parametros se entrena un
agente por cada valor, dejando el resto de hiperparámetros como en 'dqn'.
La configuración por defecto (lr=0.0001, objetivo cada 1000) aparece en los dos
barridos, así que se entrena una sola vez: 5 + 5 - 1 = 9 entrenamientos.

Los entrenamientos se lanzan varios a la vez (procesos_en_paralelo).
Si se interrumpe, al volver a ejecutarlo se salta los que ya terminaron.

Uso:
  python barrido.py            # barrido completo (~45-60 min)
  python barrido.py --prueba   # comprobación rápida con 3000 pasos (~2 min)

Resultado: resultados/barrido/resumen_barrido.csv
"""
import argparse
import contextlib
import copy
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from dqn import entrenar


def ejecutar_uno(nombre, cfg_env, cfg, doble, semilla, carpeta):
    """Entrena un agente. Su salida por pantalla va a un log.txt propio
    (si no, los mensajes de los procesos en paralelo se mezclarían)."""
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    with open(Path(carpeta) / "log.txt", "w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log):
            entrenar(cfg_env, cfg, doble, semilla, carpeta)
    return nombre


# En Windows, el código que lanza procesos tiene que ir dentro de este if
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prueba", action="store_true", help="ejecución corta para comprobar")
    args = parser.parse_args()

    with open("config/config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg_barrido = config["barrido"]
    cfg_base = copy.deepcopy(config["dqn"])
    cfg_base["pasos_totales"] = cfg_barrido["pasos_totales"]
    carpeta_base = Path("resultados") / "barrido"
    if args.prueba:
        cfg_base.update(pasos_totales=3000, inicio_aprendizaje=1000, evaluar_cada=3000,
                        episodios_evaluacion=1, episodios_evaluacion_final=2)
        carpeta_base = Path("resultados") / "barrido_prueba"

    # ------------------------------------------------ lista de entrenamientos
    trabajos = {}   # nombre -> (parámetro, valor, configuración)
    for parametro, valores in cfg_barrido["parametros"].items():
        for valor in valores:
            cfg = copy.deepcopy(cfg_base)
            cfg[parametro] = valor
            # el nombre identifica la configuración completa de los 2 parámetros
            nombre = f"lr{cfg['lr']}_obj{cfg['actualizar_objetivo_cada']}"
            trabajos.setdefault(nombre, (parametro, valor, cfg))   # evita repetir
    print(f"{len(trabajos)} entrenamientos de {cfg_base['pasos_totales']} pasos, "
          f"{cfg_barrido['procesos_en_paralelo']} a la vez")

    # ------------------------------------------------ lanzar los que faltan
    doble = cfg_barrido["metodo"] == "ddqn"
    semilla = cfg_barrido["semilla"]
    pendientes = [n for n in trabajos
                  if not (carpeta_base / n / f"final_s{semilla}.json").exists()]
    print(f"Ya hechos: {len(trabajos) - len(pendientes)} | pendientes: {len(pendientes)}")

    with ProcessPoolExecutor(max_workers=cfg_barrido["procesos_en_paralelo"]) as pool:
        futuros = [pool.submit(ejecutar_uno, n, config["entorno"], trabajos[n][2],
                               doble, semilla, carpeta_base / n) for n in pendientes]
        for i, futuro in enumerate(as_completed(futuros), start=1):
            nombre = futuro.result()      # si un entrenamiento falla, el error sale aquí
            print(f"  [{i}/{len(pendientes)}] terminado: {nombre}")

    # ------------------------------------------------ resumen en una tabla
    filas = []
    for nombre, (parametro, valor, cfg) in trabajos.items():
        carpeta = carpeta_base / nombre
        with open(carpeta / f"final_s{semilla}.json", encoding="utf-8") as f:
            final = json.load(f)
        evals = pd.read_csv(carpeta / f"evaluaciones_s{semilla}.csv")
        es_defecto = (cfg["lr"] == config["dqn"]["lr"] and
                      cfg["actualizar_objetivo_cada"] == config["dqn"]["actualizar_objetivo_cada"])
        # la configuración por defecto sirve para los dos barridos: se pone dos veces
        barridos = list(cfg_barrido["parametros"]) if es_defecto else [parametro]
        for p in barridos:
            filas.append({"parametro": p, "valor": cfg[p], "nombre": nombre,
                          "retorno_final_medio": final["retorno_medio"],
                          "retorno_final_std": final["retorno_std"],
                          "mejor_eval_intermedia": evals["retorno_medio"].max(),
                          "minutos": final["minutos_entrenamiento"]})
    resumen = pd.DataFrame(filas).sort_values(["parametro", "valor"])
    resumen.to_csv(carpeta_base / "resumen_barrido.csv", index=False)
    print("\n", resumen.to_string(index=False))
