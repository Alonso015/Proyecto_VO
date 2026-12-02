# AirSpell

Proyecto de Visión por Ordenador (3º, Comillas ICAI). La idea es controlar el ordenador solo con la webcam, sin tocar el teclado más que para empezar y acabar los trazos.

Tiene dos partes:

1. **Escribir en el aire.** Llevas un marcador de color en el dedo y dibujas letras delante de la cámara. El programa sigue el marcador, reconoce cada letra y, si escribes la contraseña de 4 letras en el orden correcto, se desbloquea la siguiente fase.
2. **Poses con el cuerpo.** Con la cámara fija y el fondo aprendido, se saca tu silueta y un esqueleto en estrella (cabeza y manos). A partir de ahí detecta cinco poses con los brazos: I, T, L, V y O. Estas poses son los controles del juego *Semana de finales* (está todavía en la rama `feat/juego-semana-finales`).

En `Video_visión.mp4` hay una demo de cómo funciona y en `Propuesta_AirSpell-1.pdf` está la propuesta inicial.

## Qué necesitas

- Python 3
- Una webcam
- Las librerías:

```bash
pip install opencv-python numpy imageio
```

Los scripts usan rutas relativas (`data/...`, `fotos_damero/...`), así que hay que lanzarlos **desde la carpeta raíz del repo**.

## Cómo se usa

### 1. Calibrar la cámara (solo una vez)

```bash
python src/calibration.py
```

Usa las fotos del damero de `fotos_damero/` y guarda los parámetros en `data/calibration/calibration.npz`. Ya hay una calibración guardada, así que si usas la misma cámara te lo puedes saltar. Para ver la imagen corregida en directo:

```bash
python src/undistort.py
```

### 2. Ajustar el color del marcador

```bash
python src/hsv_ranges.py
```

Mueve las barras hasta que en la máscara solo se vea el marcador y copia los valores en `LOWER_MARKER` y `UPPER_MARKER` al principio de `src/marker_tracker.py`. Depende mucho de la luz, así que conviene hacerlo cada vez que cambias de sitio.

### 3. Lanzar el programa

```bash
python src/marker_tracker.py
```

Teclas:

| Tecla | Qué hace |
|-------|----------|
| `s` / `e` | Empezar / terminar un trazo |
| `t` | Modo plantillas (para grabar tus propias letras) |
| `1`–`5` | En modo plantillas, elegir la letra (L, V, Z, C, S) |
| `u` | Borrar la última plantilla de esa letra |
| `b` | Fase 2: aprender el fondo (sal del plano antes de pulsarla) |
| `c` | Borrar lo dibujado |
| `r` | Reiniciar todo y volver a bloquear |
| `q` / `Esc` | Salir |

Las letras se reconocen comparando el trazo con plantillas (`data/templates.json`), con una versión simplificada del *$1 Unistroke Recognizer*. Si no te reconoce bien las letras, graba unas cuantas plantillas tuyas con `t`: mejora bastante.

## Estructura

```
src/
  calibration.py       calibración con el damero
  undistort.py         corrección de distorsión
  hsv_ranges.py        herramienta para sacar el rango HSV del marcador
  marker_tracker.py    programa principal
  letter_recognizer.py reconocimiento de letras
  decoder.py           comprobación de la contraseña
  pose_detector.py     silueta, esqueleto en estrella y poses (fase 2)
  camera_settings.py   fija la exposición de la cámara en la fase 2
data/                  calibración y plantillas de letras
fotos_damero/          fotos usadas para calibrar
Lab_Project/           enunciado y plantilla de la asignatura
```

## Ramas

- `main`: la versión que funciona.
- `feat/...`: cada fase se ha hecho en su rama y luego se ha mergeado a `main`.
- `feat/juego-semana-finales`: el juego de la fase 2, en desarrollo.
- `fix/resolucion-camara`: arreglo para cámaras que ignoran la resolución pedida.

## Autores

Alonso y Miguel Sobral.
