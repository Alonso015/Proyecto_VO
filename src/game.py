import random
from collections import deque
import cv2
import numpy as np
import sprites as sp
import enemies as en
from enemies import Target

W, H = 320, 180          # Lienzo del juego en píxeles.
PIXEL = 4                # Ampliación hasta 1280 × 720.
POSES = ["I", "T", "L", "V", "O"]   # Poses con los brazos.

STUDENT_X = 30           # Lado izquierdo del estudiante.
FEET_Y = 165
HIT_X = en.HIT_X         # Un enemigo que llega a esta coordenada x golpea al estudiante.

SUBJECTS = ["Sistemas de Control", "Series Temporales", "Optimizacion y Simulacion",
            "Geometria Computacional", "Paradigmas de Programacion", "Vision por Ordenador"]
BOARD = ["G(s) = K / (Ts + 1)", "(1-B)(1-B^12) y = e", "min c'x  s.a. Ax <= b",
         "orient(p, q, r) > 0", "class Alumno : IAprueba", "x = K [R|t] X"]
WALL = [(70, 60, 50), (60, 70, 55), (55, 55, 75), (75, 60, 70), (50, 65, 75), (45, 45, 45)]

SEQ_LEN = [(1, 2), (1, 2), (2, 3), (2, 3), (2, 4), (3, 4)]   # Longitudes de las secuencias de cada examen.
N_ENEMIES = [11, 12, 12, 12, 13, 13]   # Huecos de enemigos de cada examen; véase enemies.COST.
MAX_ON_SCREEN = 4
SPAWN_PER_POSE = 1.6     # Segundos entre enemigos por cada pose de sus secuencias.
SPEED = 13               # Píxeles por segundo en el lienzo durante el primer examen.

# Ayudas: secuencia de poses y efecto.
POWERUPS = {"CAFE": ("I", "I"), "VOLTIO": ("V", "O", "V"), "CHULETA": ("O", "O", "O")}
POWERUP_SPRITES = {"CAFE": sp.COFFEE, "VOLTIO": sp.ENERGY, "CHULETA": sp.CHEAT_SHEET}
POWERUP_EVERY = 12.0     # Segundos entre ayudas.
COFFEE_TIME, SLOW = 5.0, 0.4
ENERGY_TIME = 4.0

# Nombre escrito debajo de cada ayuda; los de los enemigos están en enemies.py.
# La fuente de OpenCV no muestra tildes.
NAMES = {"CAFE": "Cafe", "VOLTIO": "VOLTIO", "CHULETA": "Chuleta"}

# Brazos del estudiante: izquierdo y derecho, cada uno con el codo y la mano.
# Coordenadas desde el hombro: hacia fuera y hacia arriba; fuera negativo apunta al centro.
UP_ARM, SIDE_ARM = [(0, 8), (0, 16)], [(8, 0), (16, 0)]
ARMS = {
    "NEUTRAL": ([(2, -8), (3, -16)],) * 2,
    "I": (UP_ARM,) * 2,
    "T": (SIDE_ARM,) * 2,
    "L": (UP_ARM, SIDE_ARM),
    "V": ([(6, 6), (11, 11)],) * 2,
    "O": ([(8, 13), (-7, 26)],) * 2,         # Manos juntas sobre la cabeza.
}

WHITE, GREEN, YELLOW, RED = (255, 255, 255), (80, 230, 80), (60, 230, 255), (70, 70, 255)


def random_sequence(n):
    """Genera una secuencia aleatoria distinta de las usadas por las ayudas."""
    while True:
        seq = tuple(random.choice(POSES) for _ in range(n))
        if seq not in POWERUPS.values():
            return seq


def text(img, s, org, scale=0.8, color=WHITE, thick=2, center=False):
    """Dibuja un texto con borde negro para que se lea sobre el fondo."""
    font = cv2.FONT_HERSHEY_DUPLEX
    if center:
        (tw, _), _ = cv2.getTextSize(s, font, scale, thick)
        org = (org[0] - tw // 2, org[1])
    cv2.putText(img, s, org, font, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def comment(grade):
    """Devuelve el comentario que corresponde a una nota."""
    if grade >= 10:
        return "Matricula de Honor"
    if grade >= 9:
        return "Sobresaliente (has usado ChatGPT?)"
    if grade >= 7:
        return "Notable"
    if grade >= 5:
        return "Aprobado raspado"
    return "Suspenso: nos vemos en julio"


class Game:
    def __init__(self):
        """Prepara el estado inicial del juego, las notas y las poses recientes."""
        self.state = "title"      # Estados: portada, presentación del examen, partida, resultados y boletín.
        self.state_time = 0.0
        self.wave = 0
        self.grades = []
        self.pose = "NEUTRAL"     # Pose actual del jugador, que copia el estudiante.
        self.message, self.message_time = "", 0.0
        self.ready_time = 0.0
        self.recent = deque(maxlen=4)   # Últimas poses del jugador, que aprende la red sobreajustada.

    # Lógica del juego
    def start_wave(self):
        """Prepara un nuevo examen con sus enemigos, ayudas y temporizadores."""
        self.grade = 10.0
        self.enemies, self.powerups = [], []
        self.spawned = 0
        self.spawn_timer = 2.0
        self.powerup_timer = POWERUP_EVERY / 2
        self.cheat_used = False
        self.coffee = self.energy = self.flash = 0.0
        self.state, self.state_time = "intro", 3.0
        self.voronoi = self.voronoi_cells() if SUBJECTS[self.wave].startswith("Geometria") else []

    def voronoi_cells(self):
        """Genera las celdas de Voronoi que decoran el examen de geometría."""
        subdiv = cv2.Subdiv2D((0, 0, W, H))
        for _ in range(9):
            subdiv.insert((random.uniform(70, W - 5), random.uniform(20, FEET_Y - 10)))
        facets, _ = subdiv.getVoronoiFacetList([])
        return [f.astype(np.int32) for f in facets]

    def new_seq(self, n):
        """Pide una nueva secuencia aleatoria de poses."""
        return random_sequence(n)

    def add_enemy(self, enemy):
        """Añade un enemigo a la lista de enemigos de la partida."""
        self.enemies.append(enemy)

    def say(self, message, seconds=1.2):
        """Muestra un mensaje durante el tiempo indicado."""
        self.message, self.message_time = message, seconds

    def update(self, dt, confirmed, current, ready):
        """dt: segundos desde la imagen anterior; confirmed: pose confirmada o None; current: pose actual; ready: detector calibrado."""
        dt = min(dt, 0.1)
        if current:
            self.pose = current
        self.message_time = max(self.message_time - dt, 0)

        if self.state == "title":
            # Para empezar hay que mantener los brazos abajo durante un segundo.
            self.ready_time = self.ready_time + dt if ready and current == "NEUTRAL" else 0
            if self.ready_time > 1.0:
                self.wave, self.grades = 0, []
                self.start_wave()
        elif self.state == "intro":
            self.state_time -= dt
            if self.state_time <= 0:
                self.state = "play"
        elif self.state == "play":
            self.play(dt, confirmed)
        elif self.state == "results":
            self.state_time -= dt
            if self.state_time <= 0:
                self.wave += 1
                if self.wave == len(SUBJECTS):
                    self.state = "bulletin"
                else:
                    self.start_wave()

    def play(self, dt, confirmed):
        """Gestiona los enemigos, las ayudas y la nota durante un examen."""
        self.coffee = max(self.coffee - dt, 0)
        self.energy = max(self.energy - dt, 0)
        self.flash = max(self.flash - dt, 0)
        enemy_dt = dt * (SLOW if self.coffee > 0 else 1)

        # Nuevos enemigos.
        self.spawn_timer -= dt
        if self.spawn_timer <= 0 and self.spawned < N_ENEMIES[self.wave] and len(self.enemies) < MAX_ON_SCREEN:
            kind = random.choice(en.WAVES[self.wave])
            n = en.clamp(random.randint(*SEQ_LEN[self.wave]) + en.TYPES[kind][3], 1, 4)
            speed = SPEED * (1 + 0.06 * self.wave)
            self.enemies += en.spawn(kind, W + 5, random.randint(en.Y_MIN, en.Y_MAX), speed, n,
                                     self.new_seq, self.recent)
            cost = en.COST.get(kind, 1)      # Los enemigos que generan otros cuentan como varios.
            self.spawned += cost
            self.spawn_timer = cost * (SPAWN_PER_POSE * sum(SEQ_LEN[self.wave]) / 2 + 1.0)   # Tiempo para completar las secuencias.

        # Nueva ayuda.
        self.powerup_timer -= dt
        if self.powerup_timer <= 0 and not self.powerups:
            kinds = [k for k in POWERUPS if not (k == "CHULETA" and self.cheat_used)]
            kind = random.choice(kinds)
            self.powerups.append(Target(kind, POWERUP_SPRITES[kind], POWERUPS[kind], W + 5, 64, 14, NAMES[kind]))
            self.powerup_timer = POWERUP_EVERY

        # Mueve los elementos; los enemigos que llegan al estudiante bajan la nota.
        for enemy in list(self.enemies):
            enemy.update(enemy_dt, self)
            if enemy.x <= HIT_X and enemy in self.enemies:
                self.enemies.remove(enemy)
                self.grade = max(self.grade - enemy.damage, 0)
                self.flash = 0.3
                extra = en.HIT_MESSAGES.get(enemy.kind)
                self.say(f"-{enemy.damage}  Nota: {self.grade:.0f}" + (f"  ({extra})" if extra else ""))
        if en.merge_branches(self.enemies, self.new_seq):
            self.say("Merge conflict!")
        for powerup in list(self.powerups):
            powerup.x -= powerup.speed * dt
            if powerup.x < -20:
                self.powerups.remove(powerup)

        if confirmed:
            self.on_pose(confirmed)

        # Fin del examen.
        if self.spawned >= N_ENEMIES[self.wave] and not self.enemies:
            self.grades.append(self.grade)
            self.state, self.state_time = "results", 3.0

    def on_pose(self, pose):
        """Aplica una pose confirmada a las secuencias de enemigos y ayudas."""
        steps = 2 if self.energy > 0 else 1   # Bebida energética: cada pose cuenta el doble.
        self.recent.append(pose)
        # Mientras haya una Envolvente convexa viva, protege a los demás enemigos.
        shield = any(e.kind == "ENVOLVENTE" for e in self.enemies)
        targets = [e for e in self.enemies if e.targetable and (not shield or e.kind == "ENVOLVENTE")]
        hit = False
        for target in targets + self.powerups:
            before = target.progress
            advanced = target.advance(pose, steps)
            hit = advanced or hit
            if advanced and target.progress > before and not target.done and target in self.enemies:
                target.on_progress(self)
        if not hit:
            self.say("Protegidos por la envolvente!" if shield else "bzzt!", 0.8)

        for enemy in [e for e in self.enemies if e.done]:
            self.enemies.remove(enemy)
            self.enemies += en.on_kill(enemy, self.new_seq)
            if enemy.kind in en.KILL_MESSAGES:
                self.say(en.KILL_MESSAGES[enemy.kind])
        for powerup in [p for p in self.powerups if p.done]:
            self.powerups.remove(powerup)
            if powerup.kind == "CAFE":
                self.coffee = COFFEE_TIME
                self.say("CAFE: camara lenta")
            elif powerup.kind == "VOLTIO":
                self.energy = ENERGY_TIME
                self.say("VOLTIO: poses x2")
            else:
                self.cheat_used = True
                self.enemies = []
                self.say("CHULETA: pantalla limpia")

    # Dibujo del juego
    def draw_background(self, low):
        """Dibuja la pared, la pizarra y el suelo del escenario."""
        low[:] = WALL[min(self.wave, len(WALL) - 1)]
        cv2.rectangle(low, (88, 12), (232, 58), (40, 30, 20), -1)      # Marco de la pizarra.
        cv2.rectangle(low, (91, 15), (229, 55), (50, 80, 40), -1)      # Pizarra.
        for cell in getattr(self, "voronoi", []):
            cv2.polylines(low, [cell], True, (95, 80, 90), 1)           # Celdas de Voronoi del examen de geometría.
        cv2.rectangle(low, (88, 12), (232, 58), (40, 30, 20), -1)      # Vuelve a dibujar el marco por encima de las celdas.
        cv2.rectangle(low, (91, 15), (229, 55), (50, 80, 40), -1)
        cv2.rectangle(low, (0, FEET_Y - 2), (W, H), (60, 75, 95), -1)  # Suelo.
        for x in range(0, W, 16):
            cv2.line(low, (x, FEET_Y - 2), (x, H), (50, 62, 80), 1)

    def draw_student(self, low):
        """Dibuja al estudiante y coloca sus brazos según la pose actual."""
        x, top = STUDENT_X, FEET_Y - 44
        jeans, skin = sp.PALETTE["j"], sp.PALETTE["s"]
        for hip, side in (((x + 7, top + 28), -1), ((x + 14, top + 28), 1)):
            foot = (hip[0] + side, FEET_Y)
            cv2.line(low, hip, foot, jeans, 4)
            cv2.rectangle(low, (foot[0] - 2, FEET_Y - 1), (foot[0] + 2, FEET_Y + 1), sp.PALETTE["k"], -1)
        sp.blit(low, sp.STUDENT, x, top)
        left, right = ARMS.get(self.pose, ARMS["NEUTRAL"])
        for shoulder, joints, side in (((x + 3, top + 18), left, -1), ((x + 18, top + 18), right, 1)):
            # Codo y mano desde el hombro: hacia fuera y arriba, con simetría en el lado izquierdo.
            points = [shoulder] + [(shoulder[0] + side * out, shoulder[1] - up) for out, up in joints]
            for p, q in zip(points, points[1:]):
                cv2.line(low, p, q, skin, 4)
        if self.state == "play" and self.grade < 7:
            cv2.rectangle(low, (x + 20, top + 4), (x + 21, top + 7), (240, 200, 120), -1)   # Sudor.

    @staticmethod
    def sprite_of(target):
        """Devuelve el dibujo del objetivo con el tamaño que tenga en ese momento."""
        k = getattr(target, "k", 1.0)
        return sp.scaled(target.sprite, k) if k > 1.0 else target.sprite

    def draw_sequence(self, img, target):
        """Dibuja las poses que hay que hacer encima de un enemigo o una ayuda."""
        w, _ = sp.size(self.sprite_of(target))
        cx, y = int((target.x + w / 2) * PIXEL), int(target.y * PIXEL) - 12
        x0 = cx - 13 * len(target.seq)
        cv2.rectangle(img, (x0 - 4, y - 26), (x0 + 26 * len(target.seq) + 2, y + 6), (20, 20, 20), -1)
        for i, letter in enumerate(target.seq):
            color = GREEN if i < target.progress else (YELLOW if i == target.progress and target.progress else WHITE)
            text(img, letter, (x0 + 26 * i + 4, y), 0.8, color, 2)

    def draw_name(self, img, target):
        """Escribe el nombre debajo de un enemigo o una ayuda."""
        w, h = sp.size(self.sprite_of(target))
        cx, y = int((target.x + w / 2) * PIXEL), int((target.y + h) * PIXEL) + 22
        text(img, target.label, (cx, y), 0.55, WHITE, 1, center=True)

    def draw_hull(self, img):
        """Dibuja la envolvente que protege a los enemigos mientras está activa."""
        if not any(e.kind == "ENVOLVENTE" for e in self.enemies):
            return
        points = []
        for e in self.enemies:
            w, h = sp.size(self.sprite_of(e))
            points.append(((e.x + w / 2) * PIXEL, (e.y + h / 2) * PIXEL))
        points = np.array(points, np.float32)
        if len(points) >= 2:
            hull = cv2.convexHull(points).astype(np.int32)
            cv2.polylines(img, [hull], True, (40, 140, 250), 3, cv2.LINE_AA)

    def draw(self, camera):
        """Compone la imagen del juego con los personajes, la cámara y los textos."""
        low = np.zeros((H, W, 3), np.uint8)
        self.draw_background(low)
        playing = self.state == "play"
        if playing:
            for target in self.powerups + self.enemies:
                if getattr(target, "visible", True):
                    sp.blit(low, self.sprite_of(target), target.x, target.y)
        self.draw_student(low)

        img = cv2.resize(low, (W * PIXEL, H * PIXEL), interpolation=cv2.INTER_NEAREST)
        if self.state != "bulletin":
            text(img, BOARD[self.wave], (640, 150), 0.9, WHITE, 2, center=True)

        if playing:
            self.draw_hull(img)
            for target in self.powerups + self.enemies:
                self.draw_name(img, target)
                self.draw_sequence(img, target)
            if self.flash > 0:
                img[:] = cv2.addWeighted(img, 0.6, np.full_like(img, (0, 0, 200)), 0.4, 0)

        # Cámara del jugador en la esquina superior derecha.
        small = cv2.resize(camera, (320, 180))
        img[10:190, 950:1270] = small
        cv2.rectangle(img, (948, 8), (1271, 191), WHITE, 2)

        self.draw_hud(img)
        if self.message_time > 0:
            text(img, self.message, (640, 300), 1.2, YELLOW, 2, center=True)
        return img

    def draw_hud(self, img):
        """Dibuja la nota, las ayudas y los avisos del estado de la partida."""
        if self.state == "title":
            text(img, "SEMANA DE FINALES", (640, 330), 2.2, YELLOW, 4, center=True)
            text(img, "Ponte con los brazos abajo para empezar", (640, 400), 1.0, WHITE, 2, center=True)
            return
        if self.state == "bulletin":
            self.draw_bulletin(img)
            return

        text(img, f"Examen {self.wave + 1}/6: {SUBJECTS[self.wave]}", (20, 40), 0.8, WHITE, 2)
        color = GREEN if self.grade >= 7 else (YELLOW if self.grade >= 5 else RED)
        text(img, f"Nota: {self.grade:.0f}", (20, 80), 1.1, color, 2)
        y = 115
        if self.coffee > 0:
            text(img, f"CAFE {self.coffee:.0f}s", (20, y), 0.7, YELLOW, 2)
            y += 30
        if self.energy > 0:
            text(img, f"VOLTIO x2 {self.energy:.0f}s", (20, y), 0.7, YELLOW, 2)
            y += 30
        text(img, "Chuleta: usada" if self.cheat_used else "Chuleta: disponible", (20, y), 0.6, WHITE, 1)

        if self.state == "intro":
            text(img, f"EXAMEN {self.wave + 1}", (640, 330), 2.0, YELLOW, 4, center=True)
            text(img, SUBJECTS[self.wave], (640, 400), 1.3, WHITE, 2, center=True)
        elif self.state == "results":
            text(img, f"Nota de {SUBJECTS[self.wave]}: {self.grades[-1]:.0f}", (640, 340), 1.3, YELLOW, 3, center=True)
            text(img, comment(self.grades[-1]), (640, 400), 1.0, WHITE, 2, center=True)

    def draw_bulletin(self, img):
        """Muestra las notas de los seis exámenes y la media final."""
        cv2.rectangle(img, (240, 200), (1040, 690), (235, 235, 235), -1)
        cv2.rectangle(img, (240, 200), (1040, 690), (40, 40, 40), 3)
        text(img, "BOLETIN DE NOTAS", (640, 250), 1.3, (40, 40, 40), 2, center=True)
        for i, (subject, grade) in enumerate(zip(SUBJECTS, self.grades)):
            y = 310 + 50 * i
            color = (40, 140, 40) if grade >= 5 else (40, 40, 200)
            cv2.putText(img, subject, (280, y), cv2.FONT_HERSHEY_DUPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
            cv2.putText(img, f"{grade:.0f}", (960, y), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2, cv2.LINE_AA)
        mean = sum(self.grades) / len(self.grades)
        cv2.putText(img, f"Media: {mean:.1f}  -  {comment(mean)}", (280, 650), cv2.FONT_HERSHEY_DUPLEX, 0.9,
                    (40, 40, 40), 2, cv2.LINE_AA)
