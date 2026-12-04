import cv2

EXPOSURE = -5

SETTINGS = [cv2.CAP_PROP_BACKLIGHT, cv2.CAP_PROP_AUTO_WB]


def mean_brightness(cap, frames=5):
    """Mide el brillo medio después de dejar que la cámara se estabilice."""
    for _ in range(frames + 5):
        ret, frame = cap.read()
    return float(frame.mean()) if ret else 0.0


class CameraLock:
    def __init__(self, cap):
        """Guarda la cámara e inicia los ajustes de exposición y brillo."""
        self.cap = cap
        self.saved = None     # Ajustes originales; None cuando la cámara no está bloqueada.
        self.gain = 1.0

    def lock(self):
        """Fija la exposición y calcula una ganancia para mantener el brillo."""
        if self.saved is not None:
            return
        self.saved = {p: self.cap.get(p) for p in SETTINGS}
        target = mean_brightness(self.cap, 20)   # Brillo con el ajuste automático.

        self.cap.set(cv2.CAP_PROP_BACKLIGHT, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # Modo manual.
        self.cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)

        self.gain = target / max(mean_brightness(self.cap, 10), 1.0)
        print(f"Camera locked: exposure {EXPOSURE}, gain {self.gain:.2f}")

    def apply(self, frame):
        """Aplica el ajuste fijo de brillo mientras la cámara está bloqueada."""
        if self.saved is None:
            return frame
        return cv2.convertScaleAbs(frame, alpha=self.gain)

    def unlock(self):
        """Restaura los ajustes de la cámara y la exposición automática."""
        if self.saved is None:
            return
        for p, value in self.saved.items():
            self.cap.set(p, value)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)   # Modo automático.
        self.saved = None
        self.gain = 1.0
        print("Camera settings restored")
