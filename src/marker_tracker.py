import time
import cv2
import numpy as np
from undistort import get_undistort_maps
from letter_recognizer import LetterRecognizer
from decoder import SequenceDecoder
from pose_detector import PoseDetector
from camera_settings import CameraLock
from game import Game

# Rango HSV del marcador; se ajusta con src/hsv_ranges.py.
LOWER_MARKER = (48, 93, 227)
UPPER_MARKER = (255, 255, 255)



# Área mínima del contorno, en píxeles, para aceptar una detección.
MIN_AREA = 150

kernel = np.ones((5, 5), np.uint8)

# Letras disponibles; las teclas 1 a 5 eligen la letra en modo plantillas.
LETTERS = ["L", "V", "Z", "C", "S"]

# Número mínimo de puntos de un trazo válido.
MIN_POINTS = 10

# Contraseña del sistema: secuencia de cuatro letras.
PASSWORD = ["L", "Z", "V", "C"]


def segment_marker(frame):
    """Crea y limpia una máscara para aislar el color del marcador."""
    # Separa el color del marcador en HSV, como en el Lab 1.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_MARKER, UPPER_MARKER)

    # Morfología del Lab 3: la erosión quita ruido y la dilatación rellena huecos.
    mask = cv2.erode(mask, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)
    return mask


def find_marker(mask):
    """Busca el contorno más grande del marcador y calcula su centro."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < MIN_AREA:
        return None
    M = cv2.moments(contour)
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


def main(camera_index=0, width=1280, height=720):
    """Gestiona la cámara, la contraseña, las poses y el juego completo."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Could not open the camera (index {camera_index}).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    camera_lock = CameraLock(cap)   # Exposición fija durante la fase 2.

    map1, map2 = get_undistort_maps((width, height))

    window_name = "Marker tracker - 's' start, 'e' end, 't' templates, 'u' undo, 'b' background, 'r' reset, 'c' clear, 'q' quit"
    # Ventanas ajustables con tamaño fijado para que se vea la imagen completa.
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)
    cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Mask", 480, 270)

    trajectory = []      # Trazo que se está dibujando.
    strokes = []         # Trazos terminados.
    recording = False
    prev_time = time.time()

    recognizer = LetterRecognizer("data/templates.json")
    template_mode = False   # Si es True, los trazos terminados se guardan como plantillas.
    template_letter = LETTERS[0]
    message = ""            # Resultado que aparece en pantalla.
    last_key = ""           # Última tecla pulsada, para comprobar que funciona el teclado.
    decoder = SequenceDecoder(PASSWORD)
    pose_detector = PoseDetector()
    game = None             # Juego de la fase 2; se crea al introducir la contraseña correcta.

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No frame received (the camera may have been disconnected).")
                break

            # Corrige la distorsión y muestra la imagen en espejo.
            frame = camera_lock.apply(frame)   # Ganancia fija mientras la cámara está bloqueada en la fase 2.
            # La cámara puede enviar 2560 × 1440 aunque se pida otra resolución; ajusta el tamaño sin cambiar el encuadre.
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frame = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
            frame = cv2.flip(frame, 1)

            mask = segment_marker(frame)
            spell = None

            if decoder.unlocked and not template_mode:
                # Fase 2: poses del cuerpo con el esqueleto en estrella y la resta de fondo.
                spell = pose_detector.process(frame)
                mask = pose_detector.mask
                if spell is not None:
                    print(f"Spell: {spell}")
            else:
                # Fase 1: marcador del dedo.
                center = find_marker(mask)
                if center is not None:
                    # Solo guarda los puntos mientras se está grabando el trazo.
                    if recording:
                        trajectory.append(center)
                    cv2.circle(frame, center, 10, (0, 0, 255), -1)
                # Estado del marcador para distinguir una pérdida de detección de un fallo del teclado.
                if center is not None:
                    cv2.putText(frame, "Marker: OK", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Marker: not found (tune it with hsv_ranges.py)", (20, 180),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # Dibuja los trazos terminados en azul y el actual en verde.
            for stroke in strokes:
                for p, q in zip(stroke, stroke[1:]):
                    cv2.line(frame, p, q, (255, 0, 0), 4)
            for p, q in zip(trajectory, trajectory[1:]):
                cv2.line(frame, p, q, (0, 255, 0), 4)

            if recording:
                cv2.putText(frame, f"REC {len(trajectory)} pts", (width - 260, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (0, 0, 255), 3)
            if last_key and not decoder.unlocked:
                cv2.putText(frame, f"Key: {last_key}", (width - 200, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2)

            # Sistema de seguridad: estado de la contraseña.
            decoder.update()
            if not template_mode:
                color = (0, 255, 0) if decoder.unlocked else (0, 0, 255)
                state = "UNLOCKED" if decoder.unlocked else "LOCKED"
                cv2.putText(frame, f"{state}   {decoder.display()}", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
                cv2.putText(frame, decoder.message, (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            # Modo de funcionamiento y último resultado.
            if template_mode:
                n = len(recognizer.templates.get(template_letter, []))
                info = f"TEMPLATES: letter {template_letter} ({n} saved) - keys 1-{len(LETTERS)} letter, u undo"
            else:
                info = "RECOGNITION"
            cv2.putText(frame, info, (20, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.putText(frame, message, (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

            # FPS
            now = time.time()
            dt = now - prev_time
            fps = 1 / dt
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

            output = frame
            if decoder.unlocked and not template_mode:
                # Fase 2: juego con la cámara en una esquina.
                if game is None:
                    game = Game()
                game.update(dt, spell, pose_detector.candidate, pose_detector.ref is not None)
                output = game.draw(frame)
                cv2.putText(output, f"FPS: {fps:.1f}", (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow(window_name, output)
            cv2.imshow("Mask", mask)

            # Pasa la tecla a minúscula para que funcione también con Bloq Mayús.
            code = cv2.waitKey(1) & 0xFF
            key = chr(code).lower() if code != 255 else ""
            if key:
                last_key = "Esc" if code == 27 else key
            if key == 's' and not recording:
                # Empieza un trazo nuevo.
                recording = True
                trajectory = []
            if key == 'e' and recording:
                # Termina el trazo y lo guarda.
                recording = False
                if len(trajectory) >= MIN_POINTS:
                    strokes.append(trajectory)
                    if template_mode:
                        recognizer.add_template(template_letter, trajectory)
                        message = f"Template saved for {template_letter}"
                    else:
                        letter, distance = recognizer.recognize(trajectory)
                        if letter is None:
                            message = f"Not recognized (distance {distance:.1f})"
                        else:
                            message = f"Letter: {letter} (distance {distance:.1f})"
                        decoder.add(letter)
                        print(decoder.message)
                        if decoder.unlocked:
                            strokes = []
                    print(message)
                else:
                    message = "Stroke too short"
                trajectory = []
            if key == 't':
                template_mode = not template_mode
                message = ""
            if key == 'u' and template_mode:
                # Deshacer: borra la última plantilla de la letra seleccionada.
                if recognizer.remove_last_template(template_letter):
                    message = f"Last template of {template_letter} removed"
                else:
                    message = f"No templates of {template_letter} to remove"
                print(message)
            if template_mode and key.isdigit() and 1 <= int(key) <= len(LETTERS):
                template_letter = LETTERS[int(key) - 1]
            if key == 'r':
                # Borra la secuencia y vuelve a bloquear el sistema si estaba desbloqueado.
                decoder.lock()
                strokes = []
                pose_detector = PoseDetector()
                camera_lock.unlock()
                game = None
            if key == 'b':
                # Fija la exposición y aprende el fondo de la fase 2 sin nadie delante.
                camera_lock.lock()
                pose_detector.learn_background()
            if key == 'c':
                recording = False
                trajectory = []
                strokes = []
                message = ""
            if key == 'q' or code == 27:
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera_lock.unlock()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main(camera_index=0, width=1280, height=720)
