import time


class SequenceDecoder:
    def __init__(self, password, timeout=20.0):
        """Prepara la contraseña, el tiempo de espera y la secuencia de letras."""
        self.password = list(password)
        self.timeout = timeout          # Segundos sin una letra nueva antes de borrar la secuencia.
        self.sequence = []
        self.unlocked = False
        self.message = "Write the password"
        self.last_time = time.time()

    def reset(self, reason="Sequence reset"):
        """Borra las letras introducidas y actualiza el mensaje de estado."""
        self.sequence = []
        self.message = reason

    def add(self, letter):
        """Añade una letra reconocida; None indica que el trazo no se ha reconocido."""
        if self.unlocked:
            return
        if letter is None:
            self.reset("Unrecognized stroke: sequence reset")
            return

        self.sequence.append(letter)
        self.last_time = time.time()
        self.message = f"Letter {len(self.sequence)}/{len(self.password)}: {letter}"

        if len(self.sequence) == len(self.password):
            if self.sequence == self.password:
                self.unlocked = True
                self.message = "ACCESS GRANTED"
            else:
                self.reset("Wrong password: try again")

    def update(self):
        """Se llama en cada fotograma para borrar la secuencia si se agota el tiempo de espera."""
        if self.sequence and not self.unlocked and time.time() - self.last_time > self.timeout:
            self.reset("Timeout: sequence reset")

    def lock(self):
        """Vuelve a bloquear el sistema y borra la secuencia introducida."""
        self.unlocked = False
        self.reset("Locked: write the password")

    def display(self):
        """Devuelve las letras introducidas y los huecos restantes, por ejemplo 'L Z _ _'."""
        slots = self.sequence + ["_"] * (len(self.password) - len(self.sequence))
        return " ".join(slots)
