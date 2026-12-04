# AirSpell

Proyecto final de Visión por Ordenador I, de 3.º de Ingeniería Matemática en Comillas ICAI.

El programa tiene dos fases:

1. **Seguridad:** escribir una contraseña de cuatro letras en el aire con un rotulador verde. La cámara sigue el rotulador y compara cada trazo con las plantillas guardadas.
2. **Juego:** al introducir la contraseña correcta, se desbloquea *Semana de finales*. El jugador hace poses con los brazos para eliminar enemigos y superar seis exámenes.

Usamos visión clásica con OpenCV y NumPy, sin redes neuronales.

## Entrega

- [Informe final en PDF](informe/Informe_AirSpell.pdf).
- [Vídeo final con explicación y demostración](video/AirSpell_video.mp4).
- Código del proyecto en `src/`, con los datos necesarios para ejecutarlo y las fotos de calibración.

## Instalación

Se necesita Windows, Python 3, una webcam y un rotulador o marcador verde.

Desde la carpeta raíz del proyecto:

```bash
python -m pip install -r requirements.txt
```

Los scripts usan rutas relativas, así que los comandos deben ejecutarse desde esa carpeta.

## Cómo se usa

### Calibración

Ya se incluyen los parámetros de nuestra cámara en `data/calibration/calibration.npz`. Para recalibrar con las imágenes de `fotos_damero/`:

```bash
python src/calibration.py
```

El script calcula los parámetros y el RMS y guarda el resultado antes de ejecutar el programa principal. Con otra cámara hay que tomar nuevas fotos del damero y repetir la calibración.

### Ajuste del marcador

```bash
python src/hsv_ranges.py
```

Pulsa espacio para capturar una imagen y mueve las barras hasta aislar el verde del rotulador. Copia los límites en `LOWER_MARKER` y `UPPER_MARKER`, al principio de `src/marker_tracker.py`. Conviene revisarlos si cambia la iluminación.

El programa principal utiliza la cámara de índice 0 y la herramienta HSV utiliza la de índice 1. Si no se abre la cámara correcta, cambia `camera_index` en la llamada a `main` al final del archivo correspondiente.

### Ejecución

```bash
python src/marker_tracker.py
```

La contraseña configurada es **L Z V C**. Para cada letra, pulsa `s`, dibújala y pulsa `e`.

Tras desbloquear la fase 2, sal del plano y pulsa `b` para aprender el fondo. Después vuelve a colocarte delante de la cámara con los brazos abajo. Mantén la cámara fija y deja visibles los brazos. Las poses son I, T, L, V y O; entre poses hay que bajar los brazos.

| Tecla | Función |
| --- | --- |
| `s` / `e` | Empezar / terminar un trazo |
| `t` | Entrar o salir del modo plantillas |
| `1`–`5` | Elegir L, V, Z, C o S en modo plantillas |
| `u` | Borrar la última plantilla de la letra seleccionada |
| `b` | Fijar la exposición y aprender el fondo con la escena vacía |
| `c` | Borrar los trazos dibujados |
| `r` | Reiniciar y volver a bloquear el sistema |
| `q` / `Esc` | Salir |

Si las letras se reconocen mal, se pueden grabar nuevas plantillas con `t`. Se guardan en `data/templates.json`.

## Archivos

| Ruta | Contenido |
| --- | --- |
| `src/marker_tracker.py` | Programa principal y seguimiento del rotulador |
| `src/calibration.py` | Calibración con el damero |
| `src/undistort.py` | Mapas de corrección de la distorsión |
| `src/hsv_ranges.py` | Ajuste del rango HSV del marcador |
| `src/letter_recognizer.py` | Reconocimiento de letras mediante plantillas |
| `src/decoder.py` | Comprobación de la contraseña |
| `src/pose_detector.py` | Silueta, esqueleto en estrella y poses |
| `src/camera_settings.py` | Control de exposición y brillo |
| `src/game.py` | Juego Semana de finales |
| `src/enemies.py` | Enemigos del juego |
| `src/sprites.py` | Gráficos del juego |
| `data/` | Parámetros de calibración y plantillas de letras |
| `fotos_damero/` | Las 15 imágenes utilizadas en la calibración |
| `informe/` | Informe final en PDF |
| `video/` | Vídeo final |

## Autores

Alonso Bernabé y Miguel Sobral.
