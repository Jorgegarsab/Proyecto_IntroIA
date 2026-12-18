# Proyecto_IntroIA: DQN y Double DQN en Atari Assault

Trabajo final de **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).

Un agente aprende a jugar a **Assault** (Atari 2600, `ALE/Assault-v5`) a partir de la imagen.
Se comparan dos métodos programados desde cero con PyTorch (sin Stable-Baselines3):

- **DQN** (Mnih et al., 2015), visto en clase.
- **Double DQN** (van Hasselt, Guez y Silver, 2016), no visto en clase. Solo cambia el cálculo del objetivo:
  la red online elige la acción siguiente y la red objetivo la evalúa, lo que reduce la sobrestimación de Q.

Baselines: agente aleatorio y política fija "siempre UP".

## Resultados

Evaluación final con ε = 0: 10 episodios × 3 semillas por método. 1 M de pasos de entrenamiento por ejecución.

| Método | Retorno medio ± desv. típica | Mejor episodio |
|---|---|---|
| Aleatorio | 246 ± 75 | 399 |
| Siempre "UP" | 294 ± 111 | 420 |
| DQN | 686 ± 104 | 829 |
| **Double DQN** | **805 ± 148** | **1321** |

![Curvas de aprendizaje](figuras/curvas_aprendizaje.png)

Más figuras en `figuras/` (barrido de hiperparámetros y valores Q) y vídeos del agente en `videos/`.

### Validación del barrido

Después de la comparación final se comprobó si los hiperparámetros elegidos con el barrido corto
(250 000 pasos, 1 semilla) siguen siendo mejores con 1 M de pasos. La hipótesis y el criterio se
fijaron antes de entrenar (ver `config/config.yaml`, sección `validacion`). **La hipótesis no se
cumple:** DQN con la configuración por defecto (lr 0,0001, red objetivo cada 1000) obtiene
**987 ± 352** frente a 686 ± 104 de la elegida, y gana en las 3 semillas
(`resultados/validacion_barrido.csv`). La elegida aprende más rápido al principio, pero a partir de
unos 650 000 pasos la de por defecto la supera (`figuras/validacion_barrido.png`).
Esto no cambia la comparación DQN frente a Double DQN, que se hizo con la misma configuración para
los dos métodos; Double DQN no se entrenó con la configuración por defecto.

## Hardware y coste

- **GPU:** NVIDIA RTX 5060 Laptop (8 GB). Se usó GPU (CUDA 12.8); el código también funciona en CPU, pero mucho más lento.
- **CPU:** AMD Ryzen 7 260 · **RAM:** 32 GB · Windows 11 · Python 3.12.
- **Coste por ejecución:** unos 48 min por cada 1 M de pasos, con 3 ejecuciones a la vez en la GPU.
  Cada ejecución usa unos 7 GB de RAM (memoria de repetición de 100 000 transiciones).

## Instalación

```bash
git clone https://github.com/Jorgegarsab/Proyecto_IntroIA.git
cd Proyecto_IntroIA
python -m venv venv
venv\Scripts\activate          # en Linux/Mac: source venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Notas:
- `torch==2.11.0+cu128` es la versión de PyTorch para CUDA 12.8, necesaria para las GPU RTX serie 50.
  Sin GPU NVIDIA se puede instalar `torch==2.11.0` normal.
- Se fija `ale-py==0.10.1` porque en el equipo de desarrollo el Control de aplicaciones de Windows
  bloqueaba las versiones 0.12.1 y 0.9.1.

## Cómo reproducir los experimentos

Todos los scripts se ejecutan desde la carpeta raíz del repositorio. Toda la configuración
(entorno, hiperparámetros, semillas y barrido) está en [`config/config.yaml`](config/config.yaml).

| Paso | Comando | Qué hace | Tiempo aprox. |
|---|---|---|---|
| 1 | `python explorar_entorno.py` | Describe el entorno y mide los baselines (5 semillas × 10 episodios) | 1 min |
| 2 | `python barrido.py` | Barrido de `lr` y frecuencia de la red objetivo (9 ejecuciones de 250 000 pasos) | 45 min |
| 3 | `python experimento_final.py` | DQN y Double DQN, 3 semillas, 1 M de pasos | 2 h |
| 4 | `python experimento_final.py --validacion` | Validación del barrido: DQN con la configuración por defecto, 3 semillas, 1 M de pasos | 50 min |
| 5 | `python graficas.py` | Figuras en `figuras/` y tabla final en `resultados/` | segundos |
| 6 | `python reevaluar.py` | Vuelve a evaluar los modelos entrenados con 50 partidas nuevas por modelo | 4 min |
| 7 | `python ver_agente.py --modelo resultados/final/ddqn/modelo_s0.pt` | Ver jugar a un agente (ventana + vídeo MP4) | 1 min |

`barrido.py` y `experimento_final.py` aceptan `--prueba` para hacer una ejecución corta de comprobación (~1 min).
Si se interrumpen, al volver a ejecutarlos se saltan las ejecuciones que ya terminaron.

También se puede entrenar una sola ejecución:
```bash
python dqn.py --metodo dqn  --semilla 0
python dqn.py --metodo ddqn --semilla 0 --pasos 20000 --nombre prueba
```

## Estructura del repositorio

```
config/config.yaml        configuración de todos los experimentos
entorno.py                creación del entorno con el preprocesado de Atari
explorar_entorno.py       descripción del entorno y baselines
dqn.py                    DQN y Double DQN: red, memoria de repetición y entrenamiento
barrido.py                barrido de hiperparámetros
experimento_final.py      comparación final con varias semillas
graficas.py               figuras y tabla final
reevaluar.py              comprobación de los modelos finales con más partidas
ver_agente.py             visualización y vídeo de un agente
resultados/               resultados en crudo (CSV/JSON) y modelos finales (.pt)
  baseline_*.csv/json       baselines
  barrido/                  una carpeta por configuración + resumen_barrido.csv
  final/dqn, final/ddqn     historial, evaluaciones, modelo y JSON final por semilla
  validacion/dqn_defecto    lo mismo para la validación del barrido
  validacion_barrido.csv    comparación por semilla: configuración elegida frente a por defecto
  reevaluacion.csv          retornos de las 50 partidas nuevas por modelo
  tabla_final.csv/.tex      tabla de métricas
figuras/                  figuras de la memoria
videos/                   vídeos del agente (aleatorio, distintas fases y final)
```

Los modelos intermedios (`checkpoints/`) y los del barrido no se suben por tamaño;
se regeneran al ejecutar los experimentos.

## Formulación del MDP (resumen)

- **Estado:** las 4 últimas imágenes en gris de 84×84 (`(4, 84, 84)`, uint8).
- **Acciones:** 7 discretas (NOOP, FIRE, UP, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE), repetidas 4 fotogramas.
- **Recompensa:** puntos del juego (21 por enemigo). Para aprender se recorta a su signo (0 o 1).
- **γ = 0,99.** Estocasticidad: *sticky actions* (p = 0,25) y de 1 a 30 NOOP al inicio.
- **Fin:** al perder las 4 vidas. **Truncamiento:** 108 000 fotogramas.

## Reproducibilidad

Semillas fijadas en Python, NumPy, PyTorch y el entorno (`config.yaml`). Las operaciones
de la GPU (cuDNN) no son totalmente deterministas, por lo que repetir un entrenamiento puede dar
resultados ligeramente distintos.

## Referencias

- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529-533.
- van Hasselt, H., Guez, A. y Silver, D. (2016). Deep Reinforcement Learning with Double Q-learning. *AAAI*.
- Machado, M. C. et al. (2018). Revisiting the Arcade Learning Environment. *JAIR*, 61, 523-562.

## Uso de IA

Se usó Claude (Anthropic) como asistente de programación. Los detalles están en la memoria.
