import json
import os
import numpy as np

N_POINTS = 64        # Número de puntos después del remuestreo.
SQUARE_SIZE = 250    # Tamaño del cuadrado de referencia.
THRESHOLD = 40       # Distancia media máxima para aceptar una letra.


def smooth(points, k=3):
    """Suaviza el trazo para reducir el temblor al seguir el marcador."""
    points = np.asarray(points, dtype=np.float32)
    if len(points) <= k:
        return points
    kernel = np.ones(k) / k
    x = np.convolve(points[:, 0], kernel, mode="valid")
    y = np.convolve(points[:, 1], kernel, mode="valid")
    return np.stack([x, y], axis=1)


def resample(points, n=N_POINTS):
    """Reparte un número fijo de puntos a lo largo del trazo."""
    segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.concatenate([[0], np.cumsum(segments)])
    targets = np.linspace(0, distance[-1], n)
    x = np.interp(targets, distance, points[:, 0])
    y = np.interp(targets, distance, points[:, 1])
    return np.stack([x, y], axis=1)


def scale_to_square(points, size=SQUARE_SIZE):
    """Adapta el tamaño del trazo al cuadrado de referencia."""
    width, height = points.max(axis=0) - points.min(axis=0)
    return points * [size / max(width, 1e-6), size / max(height, 1e-6)]


def translate_to_origin(points):
    """Mueve el trazo para que su centro quede en el origen."""
    return points - points.mean(axis=0)


def normalize(points):
    """Suaviza el trazo y ajusta sus puntos, tamaño y posición para compararlo."""
    points = smooth(points)
    points = resample(points)
    points = scale_to_square(points)
    points = translate_to_origin(points)
    return points


def path_distance(a, b):
    """Calcula la distancia media entre los puntos de dos trazos."""
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


class LetterRecognizer:
    def __init__(self, templates_path="data/templates.json", threshold=THRESHOLD):
        """Carga las plantillas de letras y prepara el límite de reconocimiento."""
        self.templates_path = templates_path
        self.threshold = threshold
        self.templates = {}  # Cada letra guarda una lista de trazos normalizados.
        if os.path.exists(templates_path):
            with open(templates_path, encoding="utf-8") as f:
                data = json.load(f)
            self.templates = {letter: [np.array(t) for t in strokes] for letter, strokes in data.items()}

    def add_template(self, letter, points):
        """Normaliza un trazo y lo guarda como plantilla de una letra."""
        self.templates.setdefault(letter, []).append(normalize(points))
        self.save()

    def remove_last_template(self, letter):
        """Borra la última plantilla guardada de una letra."""
        if not self.templates.get(letter):
            return False
        self.templates[letter].pop()
        if not self.templates[letter]:
            del self.templates[letter]
        self.save()
        return True

    def save(self):
        """Guarda las plantillas en el archivo JSON."""
        os.makedirs(os.path.dirname(self.templates_path), exist_ok=True)
        data = {letter: [t.round(2).tolist() for t in strokes] for letter, strokes in self.templates.items()}
        with open(self.templates_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def recognize(self, points):
        """Devuelve la letra y su distancia; la letra es None si ninguna plantilla se parece lo suficiente."""
        if not self.templates:
            return None, float("inf")
        candidate = normalize(points)
        best_letter, best_distance = None, float("inf")
        for letter, strokes in self.templates.items():
            for template in strokes:
                d = path_distance(candidate, template)
                if d < best_distance:
                    best_letter, best_distance = letter, d
        if best_distance > self.threshold:
            return None, best_distance
        return best_letter, best_distance
