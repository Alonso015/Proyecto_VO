"""Enemies of the game, grouped by subject (one subject per exam).

Every enemy asks for a sequence of poses and walks towards the student. Each
type has its own sprite, name, damage and behaviour, based on a typical topic
of the subject (a badly tuned PID oscillates, an unstable pole accelerates
exponentially, Laplace splits into partial fractions...).
"""

import math
import random
import sprites as sp

W, H = 320, 180                 # pixel-art canvas
Y_MIN, Y_MAX = 70, 135          # spawn heights
STUDENT_CENTER = (40, 110)      # Graham turns around this point
HIT_X = 60                      # an enemy that reaches this x hits the student
MAX_TASKS = 2                   # tasks of the SCRUM master alive at the same time

# kind: (sprite, name, damage, extra poses, speed factor)
TYPES = {
    # Sistemas de Control
    "PID": (sp.PID, "PID mal sintonizado", 1, 0, 1.0),
    "POLO": (sp.POLE, "Polo inestable", 1, 0, 1.0),
    "LAPLACE": (sp.LAPLACE, "Transformada de Laplace", 1, 0, 1.0),
    "S": (sp.LAPLACE_SMALL, "Fraccion simple", 1, -9, 1.3),
    "ESCALON": (sp.STEP, "Escalon unitario", 1, 0, 1.0),
    # Series Temporales
    "DATATHON": (sp.DATATHON, "Datathon", 1, 0, 1.0),
    "SARIMA": (sp.SARIMA, "SARIMA(1,1,1)(1,1,1)12", 2, 1, 0.8),
    "OUTLIER": (sp.OUTLIER, "Outlier", 1, 0, 2.2),
    "OVERFIT": (sp.OVERFIT, "Red neuronal sobreajustada", 1, 0, 1.0),
    "RESIDUO": (sp.RESIDUAL, "Residuo no blanco", 1, 0, 1.0),
    # Optimizacion y Simulacion
    "BIGM": (sp.BIG_M, "Big-M (M = 10^6)", 2, 2, 0.6),
    "MINLOCAL": (sp.LOCAL_MIN, "Minimo local", 1, 0, 1.0),
    "NOACOTADO": (sp.UNBOUNDED, "Problema no acotado", 1, 0, 0.9),
    "GUROBI": (sp.SOLVER, "Gurobi", 1, 0, 1.0),
    # Geometria Computacional
    "ENVOLVENTE": (sp.HULL, "Envolvente convexa", 1, 0, 0.7),
    "ANTIPODA": (sp.ANTIPODAL, "Antipoda", 1, 0, 1.0),
    "GRAHAM": (sp.GRAHAM, "Algoritmo de Graham", 1, 0, 1.0),
    "VORONOI": (sp.VORONOI, "Celda de Voronoi", 1, 0, 0.8),
    # Paradigmas de Programacion
    "SOLID": (sp.SOLID, "Principios SOLID", 2, 0, 0.8),
    "LETRA": (sp.LETTER, "", 1, -9, 1.3),
    "RAMA": (sp.BRANCH, "Rama", 1, 0, 1.0),
    "MERGE": (sp.MERGE, "Merge conflict <<<<<<< HEAD", 2, 0, 0.9),
    "SINGLETON": (sp.SINGLETON, "Singleton", 1, 0, 1.0),
    "SCRUM": (sp.SCRUM, "SCRUM master", 1, 0, 1.0),
    "TAREA": (sp.TASK, "Tarea (3 story points)", 1, -9, 1.2),
    # Vision por Ordenador
    "DAMERO": (sp.CHESSBOARD, "Damero de calibracion", 1, 1, 0.9),
    "HARRIS": (sp.CORNER, "Esquina de Harris", 1, 0, 1.0),
    "RUIDO": (sp.NOISE, "Ruido sal y pimienta", 1, 0, 1.0),
}

# Enemies that appear in each exam (the others only appear from them)
WAVES = [
    ["PID", "POLO", "LAPLACE", "ESCALON"],
    ["DATATHON", "SARIMA", "OUTLIER", "OVERFIT", "RESIDUO"],
    ["BIGM", "MINLOCAL", "NOACOTADO", "GUROBI"],
    ["ENVOLVENTE", "ANTIPODA", "GRAHAM", "VORONOI"],
    ["SOLID", "RAMA", "SINGLETON", "SCRUM"],
    ["DAMERO", "HARRIS", "RUIDO"],
]

# Enemy slots of the exam that each type uses: the ones that split, come back,
# come in groups or create more enemies count as several
COST = {"LAPLACE": 2, "SARIMA": 2, "RESIDUO": 2, "MINLOCAL": 2, "SOLID": 3, "RAMA": 2,
        "SINGLETON": 2, "SCRUM": 2}

SOLID_LETTERS = {"S": "S: Single responsibility", "O": "O: Open/closed", "L": "L: Liskov",
                 "I": "I: Interface segregation", "D": "D: Dependency inversion"}

# Messages when an enemy is destroyed or when it reaches the student
KILL_MESSAGES = {
    "LAPLACE": "Fracciones simples!",
    "RESIDUO": "Queda autocorrelacion...",
    "MINLOCAL": "Seguro que es el optimo global?",
    "GUROBI": "Licencia academica caducada",
    "ENVOLVENTE": "Envolvente rota: ya no protege",
    "SOLID": "Responsabilidad unica: cada letra a lo suyo",
    "SINGLETON": "Solo puede haber uno... otra vez",
    "MERGE": "Conflicto resuelto",
    "SCRUM": "Sprint cerrado",
}
HIT_MESSAGES = {
    "GUROBI": "Optimal solution found",
    "DATATHON": "Submission a las 23:59",
    "SCRUM": "Esto cuantos story points son?",
    "OVERFIT": "Se sabia tus respuestas",
}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class Target:
    """Something with a sequence of poses: an enemy or a power-up."""

    def __init__(self, kind, sprite, seq, x, y, speed, name=""):
        self.kind, self.sprite, self.seq = kind, sprite, seq
        self.x, self.y, self.x0, self.y0 = x, y, x, y
        self.speed = speed
        self.name = self.label = name     # label: text under the sprite (may change)
        self.progress = 0                 # poses of the sequence already done
        self.t = 0.0

    def advance(self, pose, steps=1):
        """A pose was confirmed: True if it is part of this sequence."""
        if self.seq[self.progress] == pose:
            self.progress = min(self.progress + steps, len(self.seq))
            return True
        self.progress = 1 if self.seq[0] == pose else 0   # wrong pose: start again
        return self.progress > 0

    @property
    def done(self):
        return self.progress >= len(self.seq)


class Enemy(Target):
    def __init__(self, kind, seq, x, y, speed):
        sprite, name, damage, _, factor = TYPES[kind]
        super().__init__(kind, sprite, seq, x, y, speed * factor, name)
        self.base_speed = speed     # speed of the exam (for the enemies it creates)
        self.damage = damage
        self.revived = False        # Residuo, Minimo local, Singleton come back once
        self.fake = 0.0             # Minimo local: seconds playing dead
        self.partner = None         # Rama: the other branch of the merge
        self.k = 1.0                # drawing scale (Problema no acotado grows)
        self.visible = True         # Ruido blinks
        self.cycle = -1             # Gurobi, Voronoi: last jump
        self.next_task = 5.0        # SCRUM master: seconds to the next task
        self.radius = math.hypot(x - STUDENT_CENTER[0], y - STUDENT_CENTER[1])   # Graham

    @property
    def targetable(self):
        return self.fake <= 0

    def update(self, dt, game):
        self.t += dt
        t, kind = self.t, self.kind

        if self.fake > 0:
            # Minimo local playing dead: it does not move; then it gets up again
            self.fake -= dt
            self.label = "Optimo global?"
            if self.fake <= 0:
                self.label = self.name
            return

        if kind == "PID":
            # Damped oscillation (overshoot of a badly tuned PID)
            self.x -= self.speed * dt
            self.y = self.y0 + 22 * math.exp(-0.25 * t) * math.sin(5 * t)
        elif kind == "POLO":
            # Unstable pole: exponential speed
            self.x -= self.speed * min(0.3 * math.exp(0.3 * t), 3.0) * dt
        elif kind == "ESCALON":
            # Moves in steps
            self.x = self.x0 - 0.9 * self.speed * math.floor(t / 0.9)
        elif kind == "DATATHON":
            # Faster and faster while its 48 hours run out
            self.x -= self.speed * min(1 + t / 8, 3) * dt
            self.label = f"Datathon: quedan {max(0, 48 - int(4 * t))}h"
        elif kind == "NOACOTADO":
            # Grows without limit (and hits harder when it is big)
            self.x -= self.speed * dt
            self.k = min(1 + 0.08 * t, 2.2)
            self.damage = 2 if self.k > 1.6 else 1
        elif kind == "GUROBI":
            # Presolve (stopped) for 2 s, then a jump towards the student
            phase, n = t % 3.0, int(t // 3.0)
            if phase < 2.0:
                self.label = f"Gurobi: presolve... gap {max(0, 40 - 10 * n - int(5 * phase))}%"
            elif self.cycle != n:
                self.cycle = n
                self.x -= 0.35 * (self.x - HIT_X)
                self.label = self.name
        elif kind == "GRAHAM":
            # Spiral towards the student, sweeping angles
            self.radius -= self.speed * dt
            a = 0.9 * math.sin(1.2 * t)
            self.x = STUDENT_CENTER[0] + self.radius * math.cos(a)
            self.y = STUDENT_CENTER[1] - 0.45 * self.radius * math.sin(a)
            turn = "izquierda" if math.cos(1.2 * t) > 0 else "derecha: DESCARTADO!"
            self.label = f"Graham: giro a la {turn}"
        elif kind == "VORONOI":
            # Teleports to another cell every 2.2 s
            self.x -= self.speed * dt
            n = int(t // 2.2)
            if n != self.cycle:
                if self.cycle >= 0:
                    self.y = random.randint(Y_MIN, Y_MAX)
                    self.x -= 20
                self.cycle = n
        elif kind == "SCRUM":
            # Sprints (2 s fast) and retrospectives (stopped); adds tasks while alive
            if t % 3.5 < 2.0:
                self.x -= 1.4 * self.speed * dt
                self.label = self.name
            else:
                self.label = "SCRUM master: retrospectiva"
            self.next_task -= dt
            if self.next_task <= 0 and sum(e.kind == "TAREA" for e in game.enemies) < MAX_TASKS:
                self.next_task = 5.0
                game.add_enemy(Enemy("TAREA", game.new_seq(1), self.x, clamp(self.y + 14, Y_MIN, Y_MAX + 10),
                                     self.base_speed))
        elif kind == "HARRIS":
            # Follows the height of the student
            self.x -= self.speed * dt
            self.y += (STUDENT_CENTER[1] - self.y) * min(0.8 * dt, 1)
        elif kind == "RUIDO":
            # Blinks
            self.x -= self.speed * dt
            self.visible = t % 1.0 < 0.6
        else:
            self.x -= self.speed * dt
        self.y = clamp(self.y, 40, 150)

    def on_progress(self, game):
        """A pose of its sequence was done (the sequence is not complete yet)."""
        if self.kind == "ANTIPODA":
            # Jumps to the antipodal point (the other side of the screen, vertically)
            self.y = Y_MIN + Y_MAX - self.y
            self.x = min(self.x + 25, W - 15)
            game.say("Par antipodal!")


def spawn(kind, x, y, speed, n, new_seq, recent):
    """New enemies of this kind (some come in groups). recent: last poses of the player."""
    if kind == "OVERFIT" and len(recent) >= n:
        seq = tuple(recent)[-n:]     # it learned your last poses
    else:
        seq = new_seq(n)
    enemy = Enemy(kind, seq, x, y, speed)
    group = [enemy]
    if kind == "SARIMA":
        # Seasonal: they come in groups
        group.append(Enemy("SARIMA", new_seq(n), x + 45, clamp(y + 30, Y_MIN, Y_MAX), speed))
    elif kind == "OUTLIER":
        enemy.y = random.choice([Y_MIN - 20, Y_MAX + 10])
    elif kind == "RAMA":
        # Two branches that merge after 3 s (see merge_branches)
        other = Enemy("RAMA", new_seq(n), x, clamp(y + 22, Y_MIN, Y_MAX + 10), speed)
        enemy.y = clamp(y - 22, Y_MIN - 15, Y_MAX)
        enemy.name = enemy.label = "Rama main"
        other.name = other.label = "Rama feature"
        enemy.partner, other.partner = other, enemy
        group.append(other)
    return group


def on_kill(enemy, new_seq):
    """Enemies that appear when this one is destroyed."""
    kind, speed = enemy.kind, enemy.base_speed
    new = []
    if kind == "LAPLACE":
        # Splits into two partial fractions
        new = [Enemy("S", new_seq(1), enemy.x, clamp(enemy.y + dy, 40, 150), speed) for dy in (-15, 15)]
    elif kind == "RESIDUO" and not enemy.revived:
        # Still autocorrelated: it comes back once
        e = Enemy("RESIDUO", new_seq(len(enemy.seq)), min(enemy.x + 25, W - 15), enemy.y, speed)
        e.revived, e.label = True, "Residuo (sigue autocorrelado)"
        new = [e]
    elif kind == "MINLOCAL" and not enemy.revived:
        # Plays dead for 1.5 s and gets up with a new sequence
        e = Enemy("MINLOCAL", new_seq(len(enemy.seq)), enemy.x, enemy.y, speed)
        e.revived, e.fake = True, 1.5
        new = [e]
    elif kind == "SINGLETON" and not enemy.revived:
        # The same instance again (same sequence), from the start
        e = Enemy("SINGLETON", enemy.seq, W + 5, enemy.y, speed)
        e.revived, e.label = True, "Singleton: la misma instancia"
        new = [e]
    elif kind == "SOLID":
        # Single responsibility: five letters, one pose each
        for i, letter in enumerate("SOLID"):
            # Spread out (column of letters, a bit to the right of each other) so the names do not overlap
            e = Enemy("LETRA", new_seq(1), min(enemy.x + 30, W - 120) + 16 * i, 52 + 22 * i, speed)
            e.name = e.label = SOLID_LETTERS[letter]
            new.append(e)
    return new


def merge_branches(enemies, new_seq):
    """Two branches alive for 3 s merge into a merge conflict (both sequences in a row)."""
    for e in list(enemies):
        other = e.partner
        if e.kind == "RAMA" and other in enemies and e.t > 3.0 and id(e) < id(other):
            enemies.remove(e)
            enemies.remove(other)
            seq = (e.seq + other.seq)[:4]
            merged = Enemy("MERGE", seq, (e.x + other.x) / 2, (e.y + other.y) / 2, e.base_speed)
            enemies.append(merged)
            return True
    return False
