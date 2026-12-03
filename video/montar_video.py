"""Monta el vídeo de la presentación a partir de montaje.json.

Cada bloque junta sus diapositivas y clips de la demo con su audio de video/voz,
quitando los silencios largos del principio y del final de cada grabación.
Si un bloque aún no tiene audio, se usa su 'duracion' en silencio (sirve de borrador).

Uso (desde la raíz del repo):
    python video/montar_video.py --ffmpeg RUTA_A_FFMPEG [--salida video/AirSpell_video.mp4]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

# Makes the calls do nothing where claude-progress is not installed.
_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in the plugin
try:
    sys.path.insert(0, os.environ["CLAUDE_PROGRESS_DIR"]); from claude_progress import claude_progress
except Exception:
    def claude_progress(*args): pass
finally:
    sys.dont_write_bytecode = _bytecode

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.join(AQUI, "..")
DEMO = os.path.join(RAIZ, "Video_visión.mp4")
W, H, FPS = 1920, 1080, 30
FUNDIDO = 0.3            # segundos de fundido al entrar y salir de cada bloque
MARGEN = 0.4             # silencio que se añade tras la voz
RESPIRO = 0.3            # lo que se deja antes y después de la voz al recortar sus silencios
EXT_AUDIO = (".m4a", ".mp3", ".wav", ".ogg", ".aac", ".flac", ".opus")
VIDEO = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def run(ffmpeg, args):
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y"] + args, check=True)


def duracion_audio(ffmpeg, ruta):
    # ffmpeg escribe la duración en stderr al leer el archivo
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", ruta], capture_output=True, text=True, errors="ignore").stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def tramo_voz(ffmpeg, ruta):
    # Dónde empieza y acaba de verdad la voz, para quitar los silencios largos de los extremos
    total = duracion_audio(ffmpeg, ruta)
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", ruta, "-af", "silencedetect=n=-45dB:d=0.4", "-vn", "-f", "null", "-"],
                         capture_output=True, text=True, errors="ignore").stderr
    inicios = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", out)]
    finales = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", out)]
    finales += [total] * (len(inicios) - len(finales))
    # Junta los silencios separados por un clic o un ruidito de menos de 0,15 s
    huecos = []
    for i, f in zip(inicios, finales):
        if huecos and i - huecos[-1][1] < 0.15:
            huecos[-1][1] = f
        else:
            huecos.append([i, f])
    ini, fin = 0.0, total
    if huecos and huecos[0][0] < 0.4:
        ini = huecos[0][1]
    if huecos and huecos[-1][1] > total - 0.6 and huecos[-1][0] > ini:   # tras el silencio solo queda el clic de parar
        fin = huecos[-1][0]
    return max(ini - RESPIRO, 0.0), min(fin + RESPIRO, total)


def buscar_voz(nombre):
    for ext in EXT_AUDIO:
        ruta = os.path.join(AQUI, "voz", nombre + ext)
        if os.path.exists(ruta):
            return ruta
    # También vale "Diapositiva 10 lo que sea.m4a" para Diapo_10
    num = re.search(r"(\d+)$", nombre)
    if num:
        patron = re.compile(rf"diapo(sitiva)?[ _-]*0*{num.group(1)}(\D.*)?$", re.I)
        for f in sorted(os.listdir(os.path.join(AQUI, "voz"))):
            base, ext = os.path.splitext(f)
            if ext.lower() in EXT_AUDIO and patron.match(base):
                return os.path.join(AQUI, "voz", f)
    return None


def encajar():
    # Escala dentro de 1920x1080 sin deformar y rellena con el fondo oscuro de las diapositivas
    return f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x1C2420,setsar=1"


def largo(p):
    # Lo que ocupa un clip en el vídeo final (a media velocidad dura el doble)
    return (p["clip"][1] - p["clip"][0]) / p.get("velocidad", 1)


def bloque(ffmpeg, cfg, b, i, tmp):
    voz = buscar_voz(b["voz"])
    clips = sum(largo(p) for p in b["partes"] if "clip" in p)
    if voz:
        v_ini, v_fin = tramo_voz(ffmpeg, voz)
        total = v_fin - v_ini + MARGEN
    else:
        total = float(b["duracion"])
    total = max(total, clips + 2.0)
    fijas = [p for p in b["partes"] if "diapositiva" in p]
    resto = (total - clips) / max(len(fijas), 1)

    partes = []
    for k, p in enumerate(b["partes"]):
        salida = os.path.join(tmp, f"b{i:02d}_{k}.mp4")
        if "diapositiva" in p:
            img = os.path.join(AQUI, "diapositivas", f"slide{p['diapositiva']:02d}.png")
            run(ffmpeg, ["-loop", "1", "-t", f"{resto:.3f}", "-i", img, "-vf", encajar()] + VIDEO + ["-an", salida])
        else:
            x, y, w, h = cfg["recortes"][p["recorte"]]
            ini, fin = p["clip"]
            fuente = os.path.join(RAIZ, p["fuente"]) if "fuente" in p else DEMO
            lento = f"setpts=PTS/{p.get('velocidad', 1)}," if "velocidad" in p else ""
            run(ffmpeg, ["-ss", str(ini), "-t", str(fin - ini), "-i", fuente,
                         "-vf", f"crop={w}:{h}:{x}:{y}," + lento + encajar()] + VIDEO + ["-an", salida])
        partes.append(salida)

    lista = os.path.join(tmp, f"b{i:02d}.txt")
    with open(lista, "w", encoding="utf-8") as f:
        f.writelines(f"file '{p.replace(os.sep, '/')}'\n" for p in partes)
    imagen = os.path.join(tmp, f"b{i:02d}_imagen.mp4")
    run(ffmpeg, ["-f", "concat", "-safe", "0", "-i", lista, "-c", "copy", imagen])

    fundido = f"fade=t=in:st=0:d={FUNDIDO},fade=t=out:st={total - FUNDIDO:.3f}:d={FUNDIDO}"
    audio = ["-ss", f"{v_ini:.3f}", "-t", f"{v_fin - v_ini:.3f}", "-i", voz] if voz else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    salida = os.path.join(tmp, f"bloque{i:02d}.mp4")
    run(ffmpeg, ["-i", imagen] + audio + ["-map", "0:v", "-map", "1:a", "-vf", fundido,
                 "-af", f"apad,atrim=0:{total:.3f},aresample=48000", "-t", f"{total:.3f}"]
        + VIDEO + ["-c:a", "aac", "-b:a", "192k", "-ac", "2", salida])
    return salida, total, voz is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--salida", default=os.path.join(AQUI, "AirSpell_video.mp4"))
    ap.add_argument("--bloques", help="solo estos bloques, por ejemplo 1-9")
    a = ap.parse_args()

    with open(os.path.join(AQUI, "montaje.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    bloques = list(enumerate(cfg["bloques"], 1))
    if a.bloques:
        ini, fin = (int(n) for n in a.bloques.split("-"))
        bloques = [(i, b) for i, b in bloques if ini <= i <= fin]

    with tempfile.TemporaryDirectory() as tmp:
        hechos = []
        for n, (i, b) in enumerate(bloques, 1):
            claude_progress("-n", "montaje", f"{n - 1}/{len(bloques)}", b["voz"])
            ruta, dur, con_voz = bloque(a.ffmpeg, cfg, b, i, tmp)
            print(f"{b['voz']:<18} {dur:6.1f} s  {'voz' if con_voz else 'SIN VOZ (borrador)'}")
            hechos.append(ruta)
        claude_progress("-n", "montaje", f"{len(bloques)}/{len(bloques)}", "uniendo bloques")
        lista = os.path.join(tmp, "todo.txt")
        with open(lista, "w", encoding="utf-8") as f:
            f.writelines(f"file '{p.replace(os.sep, '/')}'\n" for p in hechos)
        run(a.ffmpeg, ["-f", "concat", "-safe", "0", "-i", lista, "-c", "copy", "-movflags", "+faststart", a.salida])
    claude_progress("-n", "montaje", "done", os.path.basename(a.salida))
    print("Listo:", a.salida)


if __name__ == "__main__":
    main()
