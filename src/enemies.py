import math
import random
import sprites as sp

W, H = 320, 180                 # Lienzo del juego en píxeles.
Y_MIN, Y_MAX = 70, 135          # Alturas a las que aparecen los enemigos.
STUDENT_CENTER = (40, 110)      # Punto alrededor del que gira Graham.
HIT_X = 60                      # Cuando un enemigo llega a esta coordenada x, golpea al estudiante.
MAX_TASKS = 2                   # Máximo de tareas del SCRUM master vivas a la vez.

# Tipo: dibujo, nombre, daño, poses adicionales y factor de velocidad.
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
    # Optimización y Simulación
    "BIGM": (sp.BIG_M, "Big-M (M = 10^6)", 2, 2, 0.6),
    "MINLOCAL": (sp.LOCAL_MIN, "Minimo local", 1, 0, 1.0),
    "NOACOTADO": (sp.UNBOUNDED, "Problema no acotado", 1, 0, 0.9),
    "GUROBI": (sp.SOLVER, "Gurobi", 1, 0, 1.0),
    # Geometría Computacional
    "ENVOLVENTE": (sp.HULL, "Envolvente convexa", 1, 0, 0.7),
    "ANTIPODA": (sp.ANTIPODAL, "Antipoda", 1, 0, 1.0),
    "GRAHAM": (sp.GRAHAM, "Algoritmo de Graham", 1, 0, 1.0),
    "VORONOI": (sp.VORONOI, "Celda de Voronoi", 1, 0, 0.8),
    # Paradigmas de Programación
    "SOLID": (sp.SOLID, "Principios SOLID", 2, 0, 0.8),
    "LETRA": (sp.LETTER, "", 1, -9, 1.3),
    "RAMA": (sp.BRANCH, "Rama", 1, 0, 1.0),
    "MERGE": (sp.MERGE, "Merge conflict <<<<<<< HEAD", 2, 0, 0.9),
    "SINGLETON": (sp.SINGLETON, "Singleton", 1, 0, 1.0),
    "SCRUM": (sp.SCRUM, "SCRUM master", 1, 0, 1.0),
    "TAREA": (sp.TASK, "Tarea (3 story points)", 1, -9, 1.2),
    # Visión por Ordenador
    "DAMERO": (sp.CHESSBOARD, "Damero de calibracion", 1, 1, 0.9),
    "HARRIS": (sp.CORNER, "Esquina de Harris", 1, 0, 1.0),
    "RUIDO": (sp.NOISE, "Ruido sal y pimienta", 1, 0, 1.0),
}

# Enemigos que pueden salir en cada examen; los demás aparecen a partir de ellos.
WAVES = [
    ["PID", "POLO", "LAPLACE", "ESCALON"],
    ["DATATHON", "SARIMA", "OUTLIER", "OVERFIT", "RESIDUO"],
    ["BIGM", "MINLOCAL", "NOACOTADO", "GUROBI"],
    ["ENVOLVENTE", "ANTIPODA", "GRAHAM", "VORONOI"],
    ["SOLID", "RAMA", "SINGLETON", "SCRUM"],
    ["DAMERO", "HARRIS", "RUIDO"],
]

# Huecos del examen que ocupa cada tipo: los que se dividen, vuelven,
# aparecen en grupos o crean más enemigos cuentan como varios.
COST = {"LAPLACE": 2, "SARIMA": 2, "RESIDUO": 2, "MINLOCAL": 2, "SOLID": 3, "RAMA": 2,
        "SINGLETON": 2, "SCRUM": 2}

SOLID_LETTERS = {"S": "S: Single responsibility", "O": "O: Open/closed", "L": "L: Liskov",
                 "I": "I: Interface segregation", "D": "D: Dependency inversion"}

# Mensajes al eliminar un enemigo o cuando alcanza al estudiante.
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
    """Limita un valor para que quede entre un mínimo y un máximo."""
    return max(lo, min(hi, v))


class Target:
    """Elemento con una secuencia de poses, como un enemigo o una ayuda."""

    def __init__(self, kind, sprite, seq, x, y, speed, name=""):
        """Prepara la posición, el dibujo y la secuencia de un enemigo o una ayuda."""
        self.kind, self.sprite, self.seq = kind, sprite, seq
        self.x, self.y, self.x0, self.y0 = x, y, x, y
        self.speed = speed
        self.name = self.label = name     # Texto debajo del dibujo; puede cambiar.
        self.progress = 0                 # Poses de la secuencia que ya se han hecho.
        self.t = 0.0

    def advance(self, pose, steps=1):
        """Procesa una pose confirmada y devuelve True si se avanza en la secuencia."""
        if self.seq[self.progress] == pose:
            self.progress = min(self.progress + steps, len(self.seq))
            return True
        self.progress = 1 if self.seq[0] == pose else 0   # Pose incorrecta: se reinicia el avance.
        return self.progress > 0

    @property
    def done(self):
        """Indica si se ha completado toda la secuencia de poses."""
        return self.progress >= len(self.seq)


class Enemy(Target):
    def __init__(self, kind, seq, x, y, speed):
        """Crea un enemigo con sus características y su comportamiento inicial."""
        sprite, name, damage, _, factor = TYPES[kind]
        super().__init__(kind, sprite, seq, x, y, speed * factor, name)
        self.base_speed = speed     # Velocidad del examen para los enemigos que genere.
        self.damage = damage
        self.revived = False        # Residuo, Mínimo local y Singleton vuelven una vez.
        self.fake = 0.0             # Mínimo local: segundos que se hace el muerto.
        self.partner = None         # Rama: la otra rama con la que se mezcla.
        self.k = 1.0                # Escala del dibujo; el Problema no acotado crece.
        self.visible = True         # Ruido parpadea.
        self.cycle = -1             # Último salto de Gurobi o Voronoi.
        self.next_task = 5.0        # SCRUM master: segundos hasta la siguiente tarea.
        self.radius = math.hypot(x - STUDENT_CENTER[0], y - STUDENT_CENTER[1])   # Graham

    @property
    def targetable(self):
        """Indica si el enemigo puede recibir poses en ese momento."""
        return self.fake <= 0

    def update(self, dt, game):
        """Actualiza la posición y el comportamiento del enemigo con el tiempo."""
        self.t += dt
        t, kind = self.t, self.kind

        if self.fake > 0:
            # El Mínimo local se hace el muerto: se para y después vuelve a levantarse.
            self.fake -= dt
            self.label = "Optimo global?"
            if self.fake <= 0:
                self.label = self.name
            return

        if kind == "PID":
            # Oscilación amortiguada: sobrepaso de un PID mal ajustado.
            self.x -= self.speed * dt
            self.y = self.y0 + 22 * math.exp(-0.25 * t) * math.sin(5 * t)
        elif kind == "POLO":
            # Polo inestable: la velocidad crece de forma exponencial.
            self.x -= self.speed * min(0.3 * math.exp(0.3 * t), 3.0) * dt
        elif kind == "ESCALON":
            # Se mueve a saltos.
            self.x = self.x0 - 0.9 * self.speed * math.floor(t / 0.9)
        elif kind == "DATATHON":
            # Acelera mientras se agotan sus 48 horas.
            self.x -= self.speed * min(1 + t / 8, 3) * dt
            self.label = f"Datathon: quedan {max(0, 48 - int(4 * t))}h"
        elif kind == "NOACOTADO":
            # Va creciendo y hace más daño cuando es grande.
            self.x -= self.speed * dt
            self.k = min(1 + 0.08 * t, 2.2)
            self.damage = 2 if self.k > 1.6 else 1
        elif kind == "GUROBI":
            # Se para dos segundos para el presolve y después salta hacia el estudiante.
            phase, n = t % 3.0, int(t // 3.0)
            if phase < 2.0:
                self.label = f"Gurobi: presolve... gap {max(0, 40 - 10 * n - int(5 * phase))}%"
            elif self.cycle != n:
                self.cycle = n
                self.x -= 0.35 * (self.x - HIT_X)
                self.label = self.name
        elif kind == "GRAHAM":
            # Se acerca al estudiante en espiral, recorriendo distintos ángulos.
            self.radius -= self.speed * dt
            a = 0.9 * math.sin(1.2 * t)
            self.x = STUDENT_CENTER[0] + self.radius * math.cos(a)
            self.y = STUDENT_CENTER[1] - 0.45 * self.radius * math.sin(a)
            turn = "izquierda" if math.cos(1.2 * t) > 0 else "derecha: DESCARTADO!"
            self.label = f"Graham: giro a la {turn}"
        elif kind == "VORONOI":
            # Salta a otra celda cada 2,2 segundos.
            self.x -= self.speed * dt
            n = int(t // 2.2)
            if n != self.cycle:
                if self.cycle >= 0:
                    self.y = random.randint(Y_MIN, Y_MAX)
                    self.x -= 20
                self.cycle = n
        elif kind == "SCRUM":
            # Alterna sprints rápidos de dos segundos y retrospectivas parado; añade tareas mientras vive.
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
            # Sigue la altura del estudiante.
            self.x -= self.speed * dt
            self.y += (STUDENT_CENTER[1] - self.y) * min(0.8 * dt, 1)
        elif kind == "RUIDO":
            # Parpadea.
            self.x -= self.speed * dt
            self.visible = t % 1.0 < 0.6
        else:
            self.x -= self.speed * dt
        self.y = clamp(self.y, 40, 150)

    def on_progress(self, game):
        """Se ha completado una pose del enemigo, pero aún no toda su secuencia."""
        if self.kind == "ANTIPODA":
            # Salta al punto antipodal, al otro lado de la pantalla en vertical.
            self.y = Y_MIN + Y_MAX - self.y
            self.x = min(self.x + 25, W - 15)
            game.say("Par antipodal!")


def spawn(kind, x, y, speed, n, new_seq, recent):
    """Crea enemigos de este tipo; recent contiene las últimas poses del jugador."""
    if kind == "OVERFIT" and len(recent) >= n:
        seq = tuple(recent)[-n:]     # Ha aprendido las últimas poses del jugador.
    else:
        seq = new_seq(n)
    enemy = Enemy(kind, seq, x, y, speed)
    group = [enemy]
    if kind == "SARIMA":
        # Componente estacional: aparecen en grupos.
        group.append(Enemy("SARIMA", new_seq(n), x + 45, clamp(y + 30, Y_MIN, Y_MAX), speed))
    elif kind == "OUTLIER":
        enemy.y = random.choice([Y_MIN - 20, Y_MAX + 10])
    elif kind == "RAMA":
        # Dos ramas se mezclan tras tres segundos; véase merge_branches.
        other = Enemy("RAMA", new_seq(n), x, clamp(y + 22, Y_MIN, Y_MAX + 10), speed)
        enemy.y = clamp(y - 22, Y_MIN - 15, Y_MAX)
        enemy.name = enemy.label = "Rama main"
        other.name = other.label = "Rama feature"
        enemy.partner, other.partner = other, enemy
        group.append(other)
    return group


def on_kill(enemy, new_seq):
    """Devuelve los enemigos que aparecen al eliminar este enemigo."""
    kind, speed = enemy.kind, enemy.base_speed
    new = []
    if kind == "LAPLACE":
        # Se divide en dos fracciones simples.
        new = [Enemy("S", new_seq(1), enemy.x, clamp(enemy.y + dy, 40, 150), speed) for dy in (-15, 15)]
    elif kind == "RESIDUO" and not enemy.revived:
        # Sigue autocorrelado y vuelve una vez.
        e = Enemy("RESIDUO", new_seq(len(enemy.seq)), min(enemy.x + 25, W - 15), enemy.y, speed)
        e.revived, e.label = True, "Residuo (sigue autocorrelado)"
        new = [e]
    elif kind == "MINLOCAL" and not enemy.revived:
        # Se hace el muerto 1,5 segundos y se levanta con otra secuencia.
        e = Enemy("MINLOCAL", new_seq(len(enemy.seq)), enemy.x, enemy.y, speed)
        e.revived, e.fake = True, 1.5
        new = [e]
    elif kind == "SINGLETON" and not enemy.revived:
        # Vuelve la misma instancia y la misma secuencia desde el principio.
        e = Enemy("SINGLETON", enemy.seq, W + 5, enemy.y, speed)
        e.revived, e.label = True, "Singleton: la misma instancia"
        new = [e]
    elif kind == "SOLID":
        # Responsabilidad única: cinco letras con una pose cada una.
        for i, letter in enumerate("SOLID"):
            # Reparte las letras en una columna escalonada para que no se solapen los nombres.
            e = Enemy("LETRA", new_seq(1), min(enemy.x + 30, W - 120) + 16 * i, 52 + 22 * i, speed)
            e.name = e.label = SOLID_LETTERS[letter]
            new.append(e)
    return new


def merge_branches(enemies, new_seq):
    """Mezcla dos ramas vivas tras tres segundos y combina sus secuencias en un conflicto."""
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
