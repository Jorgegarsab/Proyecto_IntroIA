"""Creación del entorno Assault con el preprocesado estándar de Atari.

Lo usan todos los scripts (exploración, entrenamiento y evaluación) para que
todos los métodos se comparen exactamente en el mismo entorno.
"""
import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

# Registra los juegos de Atari dentro de Gymnasium (ALE/...)
gym.register_envs(ale_py)


def crear_entorno(cfg, render_mode=None):
    """Devuelve el entorno ya preprocesado.

    cfg es la sección 'entorno' del config.yaml.
    El estado que devuelve es un array (4, 84, 84) de enteros 0-255.
    """
    # frameskip=1 aquí porque el salto de fotogramas lo hace AtariPreprocessing
    env = gym.make(
        cfg["id"],
        frameskip=1,
        repeat_action_probability=cfg["sticky_actions"],
        render_mode=render_mode,
    )
    # 1) repite cada acción 'frame_skip' veces y suma la recompensa
    # 2) pasa la imagen a escala de grises y la reduce a 84x84
    # 3) noop_max=30: al empezar hace entre 1 y 30 NOOP al azar (inicios distintos)
    env = AtariPreprocessing(
        env,
        frame_skip=cfg["frame_skip"],
        screen_size=cfg["tamano_imagen"],
        grayscale_obs=True,
        noop_max=30,
        terminal_on_life_loss=False,  # el episodio acaba al perder TODAS las vidas
    )
    # 4) apila las últimas 4 imágenes para que el agente vea el movimiento
    env = FrameStackObservation(env, stack_size=cfg["frames_apilados"])
    return env
