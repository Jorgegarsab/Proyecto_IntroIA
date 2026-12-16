"""DQN y Double DQN para Atari Assault (programados desde cero con PyTorch).

Los dos métodos comparten todo el código. La ÚNICA diferencia está en cómo se
calcula el objetivo (target) en la función `calcular_objetivo`:
  - DQN:        y = r + γ · max_a Q_obj(s', a)
  - Double DQN: y = r + γ · Q_obj(s', argmax_a Q_online(s', a))

Uso:
  python dqn.py --metodo dqn  --semilla 0
  python dqn.py --metodo ddqn --semilla 0 --pasos 10000 --nombre prueba
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from entorno import crear_entorno

DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================================
# 1. LA RED: estima Q(s, a) para las 7 acciones a la vez
# ======================================================================
class RedQ(nn.Module):
    """Red convolucional de Mnih et al. (2015), la misma del Tema 7."""

    def __init__(self, n_acciones):
        super().__init__()
        # Entrada: 4 imágenes de 84x84
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)   # -> 32 x 20 x 20
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)  # -> 64 x 9 x 9
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)  # -> 64 x 7 x 7
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.salida = nn.Linear(512, n_acciones)                 # un Q por acción

    def forward(self, x):
        x = x.float() / 255.0          # píxeles 0-255 -> 0-1
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.flatten(start_dim=1)     # aplana a un vector por estado
        x = F.relu(self.fc1(x))
        return self.salida(x)


# ======================================================================
# 2. MEMORIA DE REPETICIÓN (replay buffer)
# ======================================================================
class Memoria:
    """Guarda las últimas transiciones (s, a, r, s', fin) en arrays de NumPy.

    Es circular: cuando se llena, lo nuevo sobrescribe lo más antiguo.
    Las imágenes se guardan como uint8 (1 byte por píxel) para ahorrar RAM.
    """

    def __init__(self, capacidad, forma_estado):
        self.capacidad = capacidad
        self.estados = np.zeros((capacidad, *forma_estado), dtype=np.uint8)
        self.sig_estados = np.zeros((capacidad, *forma_estado), dtype=np.uint8)
        self.acciones = np.zeros(capacidad, dtype=np.int64)
        self.recompensas = np.zeros(capacidad, dtype=np.float32)
        self.fines = np.zeros(capacidad, dtype=np.float32)
        self.posicion = 0      # dónde se escribe la siguiente transición
        self.llena = False

    def guardar(self, s, a, r, s_sig, fin):
        i = self.posicion
        self.estados[i] = s
        self.acciones[i] = a
        self.recompensas[i] = r
        self.sig_estados[i] = s_sig
        self.fines[i] = fin
        self.posicion = (i + 1) % self.capacidad
        if self.posicion == 0:
            self.llena = True

    def __len__(self):
        return self.capacidad if self.llena else self.posicion

    def muestrear(self, n):
        """Devuelve n transiciones al azar ya convertidas a tensores en la GPU."""
        idx = np.random.randint(0, len(self), size=n)
        a_tensor = lambda x: torch.as_tensor(x[idx], device=DISPOSITIVO)
        return (a_tensor(self.estados), a_tensor(self.acciones),
                a_tensor(self.recompensas), a_tensor(self.sig_estados),
                a_tensor(self.fines))


# ======================================================================
# 3. FUNCIONES DEL AGENTE (misma estructura que en las prácticas)
# ======================================================================
def elegir_accion(red, estado, epsilon, n_acciones):
    """Política ε-voraz: con prob. ε acción al azar, si no la de mayor Q."""
    if random.random() < epsilon:
        return random.randrange(n_acciones)
    with torch.no_grad():
        s = torch.as_tensor(np.asarray(estado), device=DISPOSITIVO).unsqueeze(0)
        return int(red(s).argmax(dim=1).item())


def calcular_epsilon(paso, cfg):
    """ε baja en línea recta desde epsilon_inicial hasta epsilon_final."""
    pasos_decaimiento = cfg["fraccion_exploracion"] * cfg["pasos_totales"]
    fraccion = min(paso / pasos_decaimiento, 1.0)
    return cfg["epsilon_inicial"] + fraccion * (cfg["epsilon_final"] - cfg["epsilon_inicial"])


def calcular_objetivo(red, red_obj, r, s_sig, fin, gamma, doble):
    """Objetivo y de la ecuación de Bellman.  AQUÍ ESTÁ LA DIFERENCIA DQN / DDQN."""
    with torch.no_grad():
        if doble:
            # Double DQN: la red ONLINE elige la acción, la red OBJETIVO la evalúa
            mejor_accion = red(s_sig).argmax(dim=1, keepdim=True)
            q_sig = red_obj(s_sig).gather(1, mejor_accion).squeeze(1)
        else:
            # DQN: la red objetivo elige y evalúa a la vez (tiende a sobrestimar)
            q_sig = red_obj(s_sig).max(dim=1).values
        # Si el episodio terminó (fin = 1) no hay futuro: y = r
        return r + gamma * q_sig * (1.0 - fin)


def actualizar_red(red, red_obj, optimizador, memoria, cfg, doble):
    """Un paso de descenso por gradiente sobre un lote de la memoria."""
    s, a, r, s_sig, fin = memoria.muestrear(cfg["tamano_lote"])
    y = calcular_objetivo(red, red_obj, r, s_sig, fin, cfg["gamma"], doble)
    # Q(s, a) de la acción que se tomó realmente
    q = red(s).gather(1, a.unsqueeze(1)).squeeze(1)
    perdida = F.smooth_l1_loss(q, y)      # pérdida de Huber (más robusta que MSE)
    optimizador.zero_grad()
    perdida.backward()
    nn.utils.clip_grad_norm_(red.parameters(), 10.0)   # evita gradientes enormes
    optimizador.step()
    return perdida.item(), q.mean().item()


def evaluar(red, cfg_env, n_episodios, semilla_base):
    """Juega n episodios con ε = 0 (política voraz) en un entorno aparte."""
    env = crear_entorno(cfg_env)
    n_acciones = env.action_space.n
    retornos = []
    for ep in range(n_episodios):
        s, _ = env.reset(seed=semilla_base + ep)
        retorno, terminado, truncado = 0.0, False, False
        while not (terminado or truncado):
            a = elegir_accion(red, s, 0.0, n_acciones)
            s, r, terminado, truncado, _ = env.step(a)
            retorno += r
        retornos.append(retorno)
    env.close()
    return retornos


def fijar_semillas(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


# ======================================================================
# 4. BUCLE DE ENTRENAMIENTO
# ======================================================================
def entrenar(cfg_env, cfg, doble, semilla, carpeta):
    """Entrena una red y guarda curvas, evaluaciones y modelo en `carpeta`."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    fijar_semillas(semilla)

    env = crear_entorno(cfg_env)
    env.action_space.seed(semilla)
    n_acciones = env.action_space.n

    red = RedQ(n_acciones).to(DISPOSITIVO)        # red online (la que aprende)
    red_obj = RedQ(n_acciones).to(DISPOSITIVO)    # red objetivo (copia congelada)
    red_obj.load_state_dict(red.state_dict())
    optimizador = torch.optim.Adam(red.parameters(), lr=cfg["lr"])
    memoria = Memoria(cfg["tamano_memoria"], env.observation_space.shape)

    # Copias intermedias del modelo en checkpoints/ (no se suben a GitHub por tamaño)
    carpeta_ckpt = Path("checkpoints") / carpeta.name
    carpeta_ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(red.state_dict(), carpeta_ckpt / f"modelo_s{semilla}_paso0.pt")  # sin entrenar

    historial, evaluaciones = [], []
    s, _ = env.reset(seed=semilla)
    retorno_ep, pasos_ep, n_ep = 0.0, 0, 0
    perdida, q_media = float("nan"), float("nan")
    inicio = time.time()

    for paso in range(1, cfg["pasos_totales"] + 1):
        # --- actuar en el entorno
        epsilon = calcular_epsilon(paso, cfg)
        a = elegir_accion(red, s, epsilon, n_acciones)
        s_sig, r, terminado, truncado, _ = env.step(a)

        # --- guardar la transición. La recompensa se recorta a {-1, 0, +1}
        #     (en Assault 21 -> 1). Solo 'terminado' corta el futuro; si el
        #     episodio se trunca por tiempo, el estado siguiente sí tiene valor.
        memoria.guardar(s, a, np.sign(r), s_sig, float(terminado))
        s = s_sig
        retorno_ep += r      # para las curvas se usa la puntuación real del juego
        pasos_ep += 1

        if terminado or truncado:
            n_ep += 1
            historial.append({"paso": paso, "episodio": n_ep, "retorno": retorno_ep,
                              "longitud": pasos_ep, "epsilon": epsilon,
                              "perdida": perdida, "q_media": q_media})
            s, _ = env.reset()
            retorno_ep, pasos_ep = 0.0, 0

        # --- aprender
        if paso > cfg["inicio_aprendizaje"]:
            if paso % cfg["entrenar_cada"] == 0:
                perdida, q_media = actualizar_red(red, red_obj, optimizador, memoria, cfg, doble)
            if paso % cfg["actualizar_objetivo_cada"] == 0:
                red_obj.load_state_dict(red.state_dict())

        # --- copia intermedia del modelo
        if paso % cfg["guardar_modelo_cada"] == 0:
            torch.save(red.state_dict(), carpeta_ckpt / f"modelo_s{semilla}_paso{paso}.pt")

        # --- evaluación intermedia con ε = 0 (no afecta al entrenamiento)
        if paso % cfg["evaluar_cada"] == 0:
            rets = evaluar(red, cfg_env, cfg["episodios_evaluacion"], semilla_base=10_000)
            evaluaciones.append({"paso": paso, "retorno_medio": np.mean(rets),
                                 "retorno_std": np.std(rets)})
            ultimos = [h["retorno"] for h in historial[-20:]]
            vel = paso / (time.time() - inicio)
            print(f"paso {paso:>8} | ε {epsilon:.2f} | entren. (últ. 20) {np.mean(ultimos):6.1f}"
                  f" | eval ε=0 {np.mean(rets):6.1f} | Q {q_media:5.2f} | {vel:.0f} pasos/s")
    env.close()
    minutos = (time.time() - inicio) / 60

    # --- evaluación FINAL, separada del entrenamiento, con semillas nuevas
    rets_final = evaluar(red, cfg_env, cfg["episodios_evaluacion_final"], semilla_base=20_000)

    # --- guardar todo
    pd.DataFrame(historial).to_csv(carpeta / f"historial_s{semilla}.csv", index=False)
    pd.DataFrame(evaluaciones).to_csv(carpeta / f"evaluaciones_s{semilla}.csv", index=False)
    torch.save(red.state_dict(), carpeta / f"modelo_s{semilla}.pt")
    final = {"metodo": "ddqn" if doble else "dqn", "semilla": semilla,
             "retornos_eval_final": rets_final,
             "retorno_medio": float(np.mean(rets_final)),
             "retorno_std": float(np.std(rets_final)),
             "minutos_entrenamiento": minutos,
             "dispositivo": torch.cuda.get_device_name(0) if DISPOSITIVO.type == "cuda" else "cpu",
             "hiperparametros": cfg}
    with open(carpeta / f"final_s{semilla}.json", "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    print(f"Evaluación final (ε=0, {len(rets_final)} episodios): "
          f"{np.mean(rets_final):.1f} ± {np.std(rets_final):.1f}  |  {minutos:.1f} min")
    return final


# ======================================================================
# 5. EJECUCIÓN DESDE LA TERMINAL
# ======================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metodo", choices=["dqn", "ddqn"], required=True)
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--pasos", type=int, default=None, help="sustituye a pasos_totales")
    parser.add_argument("--nombre", default=None, help="subcarpeta de resultados/")
    args = parser.parse_args()

    with open("config/config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    cfg = config["dqn"]
    if args.pasos is not None:     # para pruebas cortas
        cfg["pasos_totales"] = args.pasos
        cfg["evaluar_cada"] = min(cfg["evaluar_cada"], args.pasos)
        cfg["inicio_aprendizaje"] = min(cfg["inicio_aprendizaje"], args.pasos // 2)

    nombre = args.nombre or args.metodo
    print(f"Método: {args.metodo} | semilla {args.semilla} | {cfg['pasos_totales']} pasos | {DISPOSITIVO}")
    entrenar(config["entorno"], cfg, doble=(args.metodo == "ddqn"),
             semilla=args.semilla, carpeta=Path("resultados") / nombre)
