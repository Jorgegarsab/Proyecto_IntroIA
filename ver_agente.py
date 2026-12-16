"""Ver jugar a un agente en una ventana y grabarlo en vídeo MP4.

Uso:
  python ver_agente.py --aleatorio
  python ver_agente.py --modelo resultados/dqn/modelo_s0.pt
  python ver_agente.py --modelo checkpoints/dqn/modelo_s0_paso250000.pt --video videos/dqn_250k.mp4

Teclas: 'q' en la ventana para salir antes de tiempo.
"""
import argparse
from pathlib import Path

import cv2
import torch
import yaml

from dqn import DISPOSITIVO, RedQ, elegir_accion
from entorno import crear_entorno

parser = argparse.ArgumentParser()
parser.add_argument("--modelo", help="ruta a un .pt guardado por dqn.py")
parser.add_argument("--aleatorio", action="store_true", help="agente que elige al azar")
parser.add_argument("--semilla", type=int, default=0)
parser.add_argument("--video", help="ruta del .mp4 a grabar (por defecto videos/<nombre>.mp4)")
parser.add_argument("--sin_ventana", action="store_true", help="solo graba, no muestra")
args = parser.parse_args()
if not args.modelo and not args.aleatorio:
    parser.error("indica --modelo RUTA o --aleatorio")

with open("config/config.yaml", encoding="utf-8") as f:
    cfg_env = yaml.safe_load(f)["entorno"]

# render_mode="rgb_array": env.render() devuelve la imagen original en color,
# que es la que se muestra (el agente sigue viendo la versión 84x84 en gris)
env = crear_entorno(cfg_env, render_mode="rgb_array")
n_acciones = env.action_space.n
env.action_space.seed(args.semilla)

if args.aleatorio:
    red, nombre = None, "aleatorio"
else:
    red = RedQ(n_acciones).to(DISPOSITIVO)
    red.load_state_dict(torch.load(args.modelo, map_location=DISPOSITIVO))
    red.eval()
    nombre = Path(args.modelo).parent.name + "_" + Path(args.modelo).stem

ruta_video = Path(args.video or f"videos/{nombre}.mp4")
ruta_video.parent.mkdir(parents=True, exist_ok=True)
ESCALA = 3                       # la imagen original es pequeña (210x160): se amplía x3
ancho, alto = 160 * ESCALA, 210 * ESCALA
# 15 imágenes por segundo: el juego va a 60 fps y el agente actúa 1 de cada 4
video = cv2.VideoWriter(str(ruta_video), cv2.VideoWriter_fourcc(*"mp4v"), 15, (ancho, alto))

s, info = env.reset(seed=args.semilla)
retorno, pasos, terminado, truncado = 0.0, 0, False, False
while not (terminado or truncado):
    if red is None:
        a = env.action_space.sample()
    else:
        a = elegir_accion(red, s, 0.0, n_acciones)      # política voraz (ε = 0)
    s, r, terminado, truncado, info = env.step(a)
    retorno += r
    pasos += 1

    # imagen para mostrar: RGB -> BGR (formato de OpenCV), ampliada y con el marcador
    img = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (ancho, alto), interpolation=cv2.INTER_NEAREST)
    texto = f"{nombre} | puntos {retorno:.0f} | vidas {info['lives']}"
    cv2.putText(img, texto, (5, alto - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    video.write(img)
    if not args.sin_ventana:
        cv2.imshow("Assault", img)
        if cv2.waitKey(30) & 0xFF == ord("q"):     # ~30 ms por imagen
            break

video.release()
env.close()
cv2.destroyAllWindows()
print(f"{nombre}: {retorno:.0f} puntos en {pasos} pasos. Vídeo guardado en {ruta_video}")
