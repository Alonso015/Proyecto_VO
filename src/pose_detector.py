import math
from collections import deque
import cv2
import numpy as np

# Escala de procesado; trabajar a la mitad de resolución es más rápido.
SCALE = 0.5

# Fotogramas usados para aprender el fondo vacío.
BG_FRAMES = 30

# Umbral MOG2 de distancia de Mahalanobis al cuadrado; subirlo reduce el ruido (valor por defecto: 16).
VAR_THRESHOLD = 25

# Área mínima de la silueta en píxeles de la imagen reducida.
MIN_BODY_AREA = 3000

# Una pose se confirma si aparece al menos HOLD_VOTES veces en los últimos
# HOLD_FRAMES fotogramas, para que un fotograma con ruido no reinicie la detección.
# Se consideran bajados los brazos con NEUTRAL_VOTES votos en esos fotogramas.
HOLD_FRAMES = 10
HOLD_VOTES = 7
NEUTRAL_VOTES = 5

# Umbrales respecto a la longitud de la línea de la cabeza con los brazos abajo.
RAISED = 1.2       # Brazo sobre la cabeza si su línea supera esta proporción de la referencia.
ARM_MIN = 1.0      # Longitud mínima de un brazo extendido respecto a la referencia.
ARMS_OPEN = 1.0    # Separación mínima entre las manos para distinguir V y T.
HOLE_MIN = 0.15    # Área mínima del hueco de la O, multiplicada por ref²; se ignoran los huecos pequeños.
ARM_RISE = 0.25    # O: subida mínima del antebrazo sobre el codo a mitad de camino hacia el cuerpo.
ELBOW_OUT = 0.9    # Distancia mínima que sobresale un codo desde el centroide...
ELBOW_MAX = 1.8    # ...sin llegar tan lejos como la mano de una T.
ELBOW_LOW = 0.3    # Altura máxima del codo por debajo del centroide, aproximadamente a la altura de los hombros.

BORDER = 6         # Puntos próximos al borde inferior donde la imagen corta el cuerpo.

kernel = np.ones((5, 5), np.uint8)


def segment_body(bg, small):
    """Separa a la persona del fondo y obtiene su silueta y sus huecos."""
    # Separa el primer plano del fondo fijo: 255 es primer plano y 127 es sombra.
    small = cv2.GaussianBlur(small, (5, 5), 0)
    fg = bg.apply(small, learningRate=0)
    _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

    # Morfología del Lab 3: la apertura quita ruido y el cierre rellena huecos.
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=4)
    mask = cv2.erode(mask, kernel, iterations=2)

    # Contorno mayor de la persona y sus huecos, con dos niveles de jerarquía:
    # contornos exteriores y huecos interiores.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    silhouette = np.zeros_like(mask)
    outer = [i for i in range(len(contours)) if hierarchy[0][i][3] < 0]
    if not outer:
        return silhouette, None, []
    index = max(outer, key=lambda i: cv2.contourArea(contours[i]))
    body = contours[index]
    if cv2.contourArea(body) < MIN_BODY_AREA:
        return silhouette, None, []
    holes = [contours[i] for i in range(len(contours)) if hierarchy[0][i][3] == index]
    cv2.drawContours(silhouette, [body], -1, 255, -1)
    cv2.drawContours(silhouette, holes, -1, 0, -1)
    return silhouette, body, holes


def find_extremities(contour, centroid, shape):
    """Busca la cabeza y las manos usando las distancias al contorno."""
    # Esqueleto en estrella: máximos locales de la distancia del centroide al contorno.
    points = contour[:, 0, :]
    n = len(points)
    d = np.linalg.norm(points - centroid, axis=1)

    # Suaviza la señal circular añadiendo en cada extremo los valores del extremo contrario.
    k = max(n // 100, 1)
    d = np.convolve(np.concatenate([d[-k:], d, d[:k]]), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")

    # Los puntos del borde inferior no cuentan como extremidades porque cortan el cuerpo.
    # Se conservan los bordes superior y laterales por si los brazos salen de la imagen.
    h, w = shape
    d[points[:, 1] >= h - BORDER] = 0
    d = d.astype(np.float32)

    # Un máximo local iguala el máximo de su entorno; se busca con una dilatación en una dimensión.
    win = max(n // 16, 1)
    padded = np.concatenate([d[-win:], d, d[:win]]).reshape(1, -1)
    local_max = cv2.dilate(padded, np.ones((1, 2 * win + 1), np.uint8))[0, win:-win]
    peaks = np.where((d >= local_max) & (d > d.mean()))[0]

    # Un máximo plano produce varios picos seguidos; se conserva solo uno.
    extremities = []
    last = -2 * win
    for i in peaks:
        if i - last > win:
            extremities.append(i)
        last = i
    if len(extremities) > 1 and extremities[0] + n - extremities[-1] <= win:
        extremities.pop()
    return [(int(points[i][0]), int(points[i][1])) for i in extremities]


def make_stick(centroid, point):
    """Calcula la longitud y la dirección de una línea del esqueleto."""
    dx = point[0] - centroid[0]
    dy = centroid[1] - point[1]
    # Inclinación: 90 hacia arriba, 0 horizontal y -90 hacia abajo, sin distinguir el lado.
    elevation = math.degrees(math.atan2(dy, abs(dx)))
    if elevation > 65:
        direction = "UP"          # Cabeza o brazo levantado sobre la cabeza.
    elif elevation > 25:
        direction = "DIAG_UP"     # Brazo levantado y abierto.
    elif elevation > -25:
        direction = "SIDE"        # Brazo horizontal.
    else:
        direction = None          # Brazo bajado; no se usa.
    return {"point": point, "length": math.hypot(dx, dy), "dx": dx, "direction": direction}


def pair(sticks):
    """Elige la línea más larga de cada lado del cuerpo."""
    left = [s for s in sticks if s["dx"] < 0]
    right = [s for s in sticks if s["dx"] >= 0]
    if not left or not right:
        return None
    return max(left, key=lambda s: s["length"]), max(right, key=lambda s: s["length"])


def find_elbows(extremes, sticks, centroid, ref):
    """Comprueba si los extremos de la silueta pueden ser los codos."""
    if extremes is None:
        return None
    for e in extremes:
        out = abs(e[0] - centroid[0])
        if not ELBOW_OUT * ref <= out <= ELBOW_MAX * ref or e[1] > centroid[1] + ELBOW_LOW * ref:
            return None
    return extremes


def classify_pose(sticks, ref, extremes, centroid, hole_top, top_at):
    """Identifica la pose a partir de las líneas, los codos y el hueco de los brazos."""
    groups = {"UP": [], "DIAG_UP": [], "SIDE": []}
    for s in sticks:
        if s["direction"] in groups:
            groups[s["direction"]].append(s)

    # Referencia del tamaño del cuerpo: línea de la cabeza en la pose neutra o la superior actual
    # hasta tener la referencia; el usuario empieza con los brazos abajo.
    top = max(groups["UP"], key=lambda s: s["length"]) if groups["UP"] else None
    scale = ref or (top["length"] if top else None)

    # Un brazo extendido es más largo que la línea de la cabeza; las líneas más cortas
    # suelen ser hombros o manos junto a las caderas y no se toman como brazos.
    for direction in ("DIAG_UP", "SIDE"):
        groups[direction] = [s for s in groups[direction] if scale and s["length"] >= ARM_MIN * scale]
        for s in sticks:
            if s["direction"] == direction and s not in groups[direction]:
                s["direction"] = None
    side = groups["SIDE"]

    if ref is None:
        # Sin calibrar solo se reconoce la pose neutra para obtener la referencia.
        return ("NEUTRAL" if not side and not groups["DIAG_UP"] else None), None, None

    # Brazos levantados: líneas más largas que la referencia o cortadas por el borde superior.
    raised = [s for s in groups["UP"] + groups["DIAG_UP"] if s["length"] > RAISED * ref or s["point"][1] <= 2]
    up_pair, side_pair = pair(raised), pair(side)

    def distance(hands):
        """Calcula la separación entre las manos usando la cabeza como referencia."""
        return math.dist(hands[0]["point"], hands[1]["point"]) / ref

    def forearms_rise(elbows):
        """Comprueba si los antebrazos suben desde los codos hacia la cabeza."""
        # O: a mitad de camino del codo al cuerpo, la silueta queda por encima del codo
        # porque el antebrazo sube hacia la cabeza; en la T el brazo queda horizontal.
        for e in elbows:
            middle = int((e[0] + centroid[0]) / 2)
            if e[1] - top_at(middle) < ARM_RISE * ref:
                return False
        return True

    upward = [s for s in sticks if s["direction"] in ("UP", "DIAG_UP")]
    is_v = up_pair and all(s["direction"] == "DIAG_UP" for s in up_pair) and distance(up_pair) > ARMS_OPEN

    # Codos hacia fuera a la altura de los hombros o más arriba.
    elbows = find_elbows(extremes, sticks, centroid, ref)

    if hole_top is not None:
        # Hueco sobre la cabeza que dejan los brazos al cerrarse.
        return "O", None, elbows
    if is_v:
        # En una V los puntos más exteriores son las manos y podrían confundirse con los codos.
        return "V", up_pair, None
    if elbows is not None and forearms_rise(elbows):
        # Codos hacia fuera y antebrazos hacia la cabeza: brazos doblados sobre ella,
        # con las manos juntas o apoyadas en la cabeza.
        return "O", None, elbows
    if side_pair and distance(side_pair) > ARMS_OPEN:
        return "T", side_pair, None
    if raised and len(side) == 1:
        return "L", None, None
    if up_pair:
        return "I", up_pair, None
    if raised:
        return "I", None, None
    if not side and not groups["DIAG_UP"]:
        return "NEUTRAL", None, None
    return None, None, None


def full(p):
    """Pasa un punto de la imagen reducida a las coordenadas de la imagen completa."""
    return int(p[0] / SCALE), int(p[1] / SCALE)


class PoseDetector:
    def __init__(self):
        """Prepara el fondo, la referencia del cuerpo y el historial de poses."""
        self.bg = None            # Modelo del fondo; None hasta pulsar b.
        self.learn_count = 0      # Fotogramas que faltan para aprender el fondo.
        self.mask = None          # Última silueta, que se muestra en pantalla.
        self.ref = None           # Longitud de la línea de la cabeza con brazos abajo, usada como referencia.
        self.history = deque(maxlen=HOLD_FRAMES)   # Poses de los últimos fotogramas.
        self.candidate = None     # Pose más votada en los últimos fotogramas.
        self.armed = True         # False hasta que los brazos vuelven a la posición NEUTRAL.
        self.last_pose = None     # Última pose confirmada.

    def learn_background(self):
        """Inicia el aprendizaje del fondo con la escena vacía."""
        self.bg = cv2.createBackgroundSubtractorMOG2(varThreshold=VAR_THRESHOLD, detectShadows=True)
        self.learn_count = BG_FRAMES
        self.ref = None

    def process(self, frame):
        """Detecta y dibuja el cuerpo y confirma las poses que se mantienen estables."""
        small = cv2.resize(frame, None, fx=SCALE, fy=SCALE)

        if self.bg is None or self.learn_count > 0:
            self.mask = np.zeros(small.shape[:2], np.uint8)
            if self.bg is None:
                text = "Press 'b' with nobody in the frame"
            else:
                self.bg.apply(cv2.GaussianBlur(small, (5, 5), 0), learningRate=-1)
                self.learn_count -= 1
                text = f"Learning background... {self.learn_count}"
            cv2.putText(frame, text, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            return None

        self.mask, body, holes = segment_body(self.bg, small)

        pose = None
        if body is not None:
            M = cv2.moments(body)
            centroid = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
            sticks = [make_stick(centroid, p) for p in find_extremities(body, centroid, small.shape[:2])]

            # Punto más exterior de cada lado, descartando el borde inferior que corta el cuerpo.
            # Entre los puntos casi igual de exteriores, elige el más bajo: con el antebrazo vertical
            # corresponde al codo y no a la mano.
            ups = [s["length"] for s in sticks if s["direction"] == "UP"]
            scale = self.ref or (max(ups) if ups else 0)
            points = body[:, 0, :]
            points = points[points[:, 1] < small.shape[0] - BORDER]
            extremes = None
            if len(points):
                tol = 0.1 * scale
                left = points[points[:, 0] <= points[:, 0].min() + tol]
                right = points[points[:, 0] >= points[:, 0].max() - tol]
                extremes = (left[left[:, 1].argmax()], right[right[:, 1].argmax()])

            # Hueco suficientemente grande sobre el centroide, formado por los brazos sobre la cabeza.
            ring = []
            for hole in holes:
                Mh = cv2.moments(hole)
                if Mh["m00"] > 0 and Mh["m00"] >= HOLE_MIN * scale ** 2 and Mh["m01"] / Mh["m00"] < centroid[1]:
                    ring.append(hole)

            hole_top = min(int(hole[:, 0, 1].min()) for hole in ring) if ring else None

            def top_at(x):
                """Busca el punto más alto de la silueta cerca de una columna de la imagen."""
                column = body[:, 0, :][np.abs(body[:, 0, 0] - x) <= max(0.1 * scale, 2)]
                return int(column[:, 1].min()) if len(column) else small.shape[0]

            pose, hands, elbows = classify_pose(sticks, self.ref, extremes, centroid, hole_top, top_at)
            hands_dist = math.dist(hands[0]["point"], hands[1]["point"]) / self.ref if hands and self.ref else None

            # Referencia del cuerpo: suaviza la línea de la cabeza con los brazos abajo y la mide solo
            # cuando la persona está dentro del encuadre, no mientras está entrando.
            x, y, w, h = cv2.boundingRect(body)
            inside = x > 2 and y > 2 and x + w < small.shape[1] - 2
            head = max(ups) if ups else None
            upward = [s["length"] for s in sticks if s["direction"] in ("UP", "DIAG_UP")]
            if pose == "NEUTRAL" and inside and head:
                self.ref = head if self.ref is None else 0.9 * self.ref + 0.1 * head

            # Depuración: proporción de la línea superior respecto a la referencia; supera RAISED con brazos arriba.
            if upward and self.ref:
                cv2.putText(frame, f"Top stick: {max(upward) / self.ref:.2f} x ref (raised > {RAISED})", (20, 345),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Codos en naranja, que el esqueleto en estrella no localiza directamente.
            if elbows is not None:
                for e in elbows:
                    p = full(e)
                    cv2.circle(frame, p, 10, (0, 140, 255), -1)
                    cv2.putText(frame, "ELBOW", (p[0] + 12, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)

            # Hueco de la O y la X en magenta.
            for hole in ring:
                cv2.polylines(frame, [(hole / SCALE).astype(np.int32)], True, (255, 0, 255), 3)

            # Esqueleto en estrella: une el centroide con cada extremidad.
            c = full(centroid)
            for s in sticks:
                # Brazos y cabeza en cian; líneas ignoradas de hombros o manos bajas en gris.
                color = (255, 255, 0) if s["direction"] else (128, 128, 128)
                p = full(s["point"])
                cv2.line(frame, c, p, color, 3)
                cv2.circle(frame, p, 10, (0, 0, 255), -1)
                cv2.putText(frame, s["direction"] or "-", (p[0] + 12, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.circle(frame, c, 10, (0, 255, 0), -1)

            # Distancia entre las manos.
            if hands and hands_dist:
                p, q = full(hands[0]["point"]), full(hands[1]["point"])
                cv2.line(frame, p, q, (0, 255, 255), 2)
                mid = ((p[0] + q[0]) // 2, (p[1] + q[1]) // 2 - 10)
                cv2.putText(frame, f"{hands_dist:.2f}", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            # Seguimiento: rectángulo que rodea el cuerpo.
            cv2.rectangle(frame, full((x, y)), full((x + w, y + h)), (0, 255, 0), 2)

        # Votación de las poses de los últimos HOLD_FRAMES fotogramas.
        self.history.append(pose)
        votes = [p for p in self.history if p is not None]
        self.candidate = max(set(votes), key=votes.count) if votes else None

        confirmed = None
        if self.history.count("NEUTRAL") >= NEUTRAL_VOTES:
            self.armed = True
        elif self.candidate and self.armed and self.history.count(self.candidate) >= HOLD_VOTES:
            confirmed = self.candidate
            self.last_pose = self.candidate
            self.armed = False
            self.history.clear()

        cv2.putText(frame, f"Pose: {pose or '-'}", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        if self.last_pose:
            cv2.putText(frame, f"Spell: {self.last_pose}", (20, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        if not self.armed:
            cv2.putText(frame, "Arms down to cast again", (20, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if self.ref is None:
            cv2.putText(frame, "Stand with arms down", (20, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return confirmed
