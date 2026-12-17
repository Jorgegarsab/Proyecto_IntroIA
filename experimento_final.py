"""Paso 4: comparación final DQN vs Double DQN con varias semillas.

Entrena cada método de config.yaml -> final.metodos con cada semilla de
final.semillas, usando los hiperparámetros elegidos en el barrido.
Los dos métodos usan exactamente la misma configuración (comparación justa).

Uso:
  python experimento_final.py            # 6 entrenamientos de 1 M de pasos (~2 h)
  python experimento_final.py --prueba   # comprobación rápida (~1 min)
  python experimento_final.py --validacion   # validación del barrido: DQN con la
                                             # configuración por defecto (~50 min)

Resultados: resultados/final/<metodo>/  (historial, evaluaciones, modelo y final_s<semilla>.json)
            resultados/validacion/<metodo>_defecto/  (con --validacion)
"""
import argparse
import contextlib
import copy
import ctypes
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from dqn import entrenar


def ejecutar_uno(nombre, cfg_env, cfg, doble, semilla, carpeta):
    """Entrena un agente y escribe sus mensajes en log_s<semilla>.txt.
    buffering=1: el log se actualiza línea a línea y se puede seguir el progreso."""
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    with open(Path(carpeta) / f"log_s{semilla}.txt", "w", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log):
            entrenar(cfg_env, cfg, doble, semilla, carpeta)
    return nombre


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prueba", action="store_true", help="ejecución corta para comprobar")
    parser.add_argument("--validacion", action="store_true",
                        help="entrena DQN con la configuración por defecto (sección validacion)")
    args = parser.parse_args()

    with open("config/config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg_final = config["final"]
    cfg = copy.deepcopy(config["dqn"])
    cfg.update(cfg_final["hiperparametros_elegidos"])     # valores del barrido
    carpeta_base = Path("resultados") / "final"
    sufijo = ""                                           # nombre de la subcarpeta: <metodo><sufijo>
    if args.validacion:
        # Misma configuración, pero con los hiperparámetros por defecto
        cfg_final = config["validacion"]
        cfg.update(cfg_final["hiperparametros"])
        carpeta_base = Path("resultados") / "validacion"
        sufijo = "_defecto"   # también da un nombre distinto a la carpeta de checkpoints
    if args.prueba:
        cfg.update(pasos_totales=3000, inicio_aprendizaje=1000, evaluar_cada=3000,
                   episodios_evaluacion=1, episodios_evaluacion_final=2)
        carpeta_base = Path(str(carpeta_base) + "_prueba")

    # Evita que Windows suspenda el equipo mientras dura el experimento
    # (solo mientras este programa está abierto; no cambia ninguna configuración)
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    # Lista de entrenamientos, ordenada por semilla para que en cada tanda
    # haya de los dos métodos
    trabajos = [(m, s) for s in cfg_final["semillas"] for m in cfg_final["metodos"]]
    pendientes = [(m, s) for m, s in trabajos
                  if not (carpeta_base / f"{m}{sufijo}" / f"final_s{s}.json").exists()]
    print(f"{len(trabajos)} entrenamientos de {cfg['pasos_totales']} pasos | "
          f"pendientes: {len(pendientes)} | {cfg_final['procesos_en_paralelo']} a la vez")
    print(f"lr = {cfg['lr']} | red objetivo cada {cfg['actualizar_objetivo_cada']} pasos")

    with ProcessPoolExecutor(max_workers=cfg_final["procesos_en_paralelo"]) as pool:
        futuros = [pool.submit(ejecutar_uno, f"{m} semilla {s}", config["entorno"], cfg,
                               m == "ddqn", s, carpeta_base / f"{m}{sufijo}")
                   for m, s in pendientes]
        for i, futuro in enumerate(as_completed(futuros), start=1):
            print(f"  [{i}/{len(pendientes)}] terminado: {futuro.result()}", flush=True)
    print("Experimento terminado.")
