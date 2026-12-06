#!/usr/bin/env python3
"""Gera um video vertical (1080x1920) de fatos curiosos a partir de um spec JSON e dos audios.

Uso:  python3 gerar_video.py spec.json pasta_dos_audios saida.mp4 [--preview]

- spec.json: veja specs/video-02.json (exemplo).
- pasta_dos_audios: um mp3 por cena, com o nome <id da cena>.mp3 (hook.mp3, f1.mp3 ... outro.mp3).
- Os textos entram na tela no ritmo da fala: o script mede as pausas de cada audio.
- --preview: salva so um quadro de cada cena em <saida>_preview/ (rapido, para conferir o layout).
Precisa de: ffmpeg, python3 com numpy, opencv e pillow, fontes Liberation Sans e Noto Color Emoji.
"""
import json, math, os, re, subprocess, sys, tempfile
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
PRE, TAIL = 0.25, 0.6
BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
EMOJI = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
PALETTES = [((90, 120, 10), (230, 200, 40)), ((15, 15, 60), (90, 40, 150)),
            ((10, 40, 100), (0, 150, 170)), ((20, 70, 90), (60, 170, 160)),
            ((130, 65, 0), (245, 175, 35)), ((60, 10, 20), (200, 90, 35))]
HOOK_BG = ((40, 10, 90), (140, 30, 150))
OUTRO_BG = ((20, 20, 70), (100, 45, 160))
WARNINGS = []

_fonts, _emoji = {}, {}
def font(sz):
    if sz not in _fonts:
        _fonts[sz] = ImageFont.truetype(BOLD, sz)
    return _fonts[sz]

def emoji(ch, px):
    if ch not in _emoji:
        im = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((0, 0), ch, font=ImageFont.truetype(EMOJI, 109), embedded_color=True)
        bb = im.getbbox()
        _emoji[ch] = im.crop(bb) if bb else None
    raw = _emoji[ch]
    if raw is None:
        return None
    px = max(2, int(px))
    return raw.resize((px, max(2, int(px * raw.height / raw.width))), Image.LANCZOS)

def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))

def ease_out(u):
    return 1 - (1 - clamp(u)) ** 3

def pop(t, t0, dur=0.5):
    if t < t0:
        return 0.0
    u = clamp((t - t0) / dur)
    c1 = 1.70158
    return 1 + (c1 + 1) * (u - 1) ** 3 + c1 * (u - 1) ** 2

def gradient(c1, c2):
    y = np.linspace(0, 1, H)[:, None, None]
    g = np.array(c1, np.float32) * (1 - y) + np.array(c2, np.float32) * y
    return np.repeat(g, W, axis=1).astype(np.uint8)

def bubbles(base, t, seed, n=16, alpha=0.13):
    rng = np.random.RandomState(seed)
    ov = base.copy()
    for i in range(n):
        x, r = rng.randint(0, W), rng.randint(30, 110)
        sp, ph = rng.uniform(40, 120), rng.uniform(0, 2000)
        y = H + r - ((t * sp + ph) % (H + 2 * r))
        cv2.circle(ov, (int(x + 25 * math.sin(t * 0.8 + i)), int(y)), int(r), (255, 255, 255), -1, cv2.LINE_AA)
    return cv2.addWeighted(ov, alpha, base, 1 - alpha, 0)

def wrap(text, size, maxw=840):
    f, lines, cur = font(size), [], ""
    for w in text.split():
        trial = (cur + " " + w).strip()
        if f.getlength(trial) <= maxw or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines

class Item:
    def __init__(self, text, size, y, t0, lead=1.18):
        self.size, self.y, self.t0, self.lead = size, y, t0, lead
        self.lines = wrap(text, size)
        self.h = int(len(self.lines) * size * lead)

def draw_items(layer, items, t):
    d = ImageDraw.Draw(layer)
    for it in items:
        u = ease_out((t - it.t0) / 0.45)
        if u <= 0:
            continue
        a, off, f = int(255 * u), int((1 - u) * 40), font(it.size)
        for i, line in enumerate(it.lines):
            d.text((W // 2, it.y + int(i * it.size * it.lead) + off), line, font=f, anchor="ma",
                   fill=(255, 255, 255, a), stroke_width=max(4, it.size // 14),
                   stroke_fill=(0, 0, 0, int(a * 0.85)))

def paste_emoji(img, ch, cx, cy, px, rot=0):
    em = emoji(ch, px) if ch else None
    if em is None:
        return
    if rot:
        em = em.rotate(rot, expand=True, resample=Image.BICUBIC)
    img.paste(em, (int(cx - em.width / 2), int(cy - em.height / 2)), em)

# ------------------------------------------------------------------ audio
def audio_info(path):
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                               capture_output=True, text=True).stdout.strip())
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af",
                          "silencedetect=noise=-32dB:d=0.12", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    durs = [float(x) for x in re.findall(r"silence_duration: ([\d.]+)", err)]
    while len(durs) < len(starts):
        durs.append(max(0.0, dur - starts[len(durs)]))
    sil = list(zip(starts, [s + d for s, d in zip(starts, durs)]))
    s0, e0, pauses = 0.0, dur, []
    for a, b in sil:
        if a < 0.05:
            s0 = b
        elif b >= dur - 0.05:
            e0 = a
        else:
            pauses.append((a, b))
    return dur, s0, e0, pauses

def beat_times(says, info):
    dur, s0, e0, pauses = info
    total = sum(len(s) + 1 for s in says)
    times, pos = [], 0
    for i, s in enumerate(says):
        if i == 0:
            t = s0 + 0.15
        else:
            est = s0 + (e0 - s0) * pos / total
            cand = [b for a, b in pauses if abs(b - est) <= 0.8]
            t = min(cand, key=lambda x: abs(x - est)) if cand else est
        times.append(PRE + t)
        pos += len(s) + 1
    return times

# ------------------------------------------------------------------ scenes
def make_scene(sc, idx, adir):
    path = os.path.join(adir, sc["id"] + ".mp3")
    info = audio_info(path)
    dur = round((PRE + info[0] + TAIL) * FPS) / FPS
    beats = sc["beats"]
    times = beat_times([b["say"] for b in beats], info)
    kind = sc["type"]
    items = []
    if kind == "hook":
        spec = [(190, 760, 1.0), (78, 990, 1.18), (78, 1100, 1.18), (66, 1260, 1.18)]
        for i, b in enumerate(beats):
            sz, y, ld = spec[min(i, len(spec) - 1)]
            items.append(Item(b["show"], sz, y, times[i], ld))
        bg, main_px, main_y = HOOK_BG, 380, 440
    elif kind == "outro":
        y = 700
        for i, b in enumerate(beats):
            sz = 88 if i == 0 else 66
            it = Item(b["show"], sz, y, times[i], 1.1)
            items.append(it)
            y += it.h + 40
        bg, main_px, main_y = OUTRO_BG, 300, 440
    else:
        title = Item(beats[0]["show"], 92, 710, times[0])
        if len(title.lines) > 2:
            WARNINGS.append(f"{sc['id']}: titulo com {len(title.lines)} linhas, encurte: {beats[0]['show']}")
        items.append(title)
        y = 710 + title.h + 40
        for i, b in enumerate(beats[1:], 1):
            it = Item(b["show"], 58, y, times[i])
            items.append(it)
            y += it.h + 26
        if y > 1520:
            WARNINGS.append(f"{sc['id']}: texto desce ate y={y}, pode ficar sob a legenda do TikTok; encurte")
        bg = sc.get("bg") or PALETTES[idx % len(PALETTES)]
        main_px, main_y = 300, 430
        items.append(Item(sc.get("label", "FATO"), 56, 185, 0.1, 1.0))
    e1, e2 = sc.get("emoji"), sc.get("emoji2")
    e2t = times[min(sc.get("emoji2_beat", 1), len(times) - 1)]

    def fn(t):
        base = bubbles(gradient(*bg), t, idx + 1)
        img = Image.fromarray(base).convert("RGBA")
        paste_emoji(img, e1, W / 2, main_y + 14 * math.sin(t * 2), main_px * pop(t, 0.15, 0.6), rot=6 * math.sin(t * 1.6))
        if e2:
            p = pop(t, e2t, 0.5)
            if p > 0:
                paste_emoji(img, e2, W / 2 + 230, main_y - 70, 150 * p)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_items(layer, items, t)
        img.alpha_composite(layer)
        arr = np.array(img.convert("RGB"))
        f = min(clamp(t / 0.25), clamp((dur - t) / 0.25))
        return cv2.convertScaleAbs(arr, alpha=f) if f < 1 else arr
    print(f"  {sc['id']}: dur {dur:.1f}s, textos em {[round(x, 2) for x in times]}", flush=True)
    return dur, fn, path

def render(fn, dur, out):
    tmp = out + ".tmp.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
                          "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for i in range(int(round(dur * FPS))):
        p.stdin.write(fn(i / FPS).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise SystemExit("ffmpeg falhou ao renderizar uma cena")
    os.replace(tmp, out)

def main():
    spec_path, adir, outp = sys.argv[1:4]
    preview = "--preview" in sys.argv
    spec = json.load(open(spec_path, encoding="utf-8"))
    scenes, fi = [], 0
    for sc in spec["scenes"]:
        if sc["type"] == "fact":
            fi += 1
        scenes.append(make_scene(sc, fi, adir))
    for w in WARNINGS:
        print("AVISO:", w)
    total = sum(d for d, _, _ in scenes)
    print(f"duracao total: {total:.1f}s")
    if preview:
        pdir = outp + "_preview"
        os.makedirs(pdir, exist_ok=True)
        for (d, fn, _), sc in zip(scenes, spec["scenes"]):
            Image.fromarray(fn(d - 0.9)).save(f"{pdir}/{sc['id']}.png")
        print("previews em", pdir)
        return
    tmpd = tempfile.mkdtemp(prefix="vid_")
    files = []
    for k, (d, fn, _) in enumerate(scenes):
        f = os.path.join(tmpd, f"s{k}.mp4")
        print("renderizando", spec["scenes"][k]["id"], flush=True)
        render(fn, d, f)
        files.append(f)
    lst = os.path.join(tmpd, "list.txt")
    open(lst, "w").write("".join(f"file '{f}'\n" for f in files))
    mudo = os.path.join(tmpd, "mudo.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", mudo], check=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", mudo]
    for _, _, ap in scenes:
        cmd += ["-i", ap]
    for f in (110, 164.81, 220, 261.63, 329.63):
        cmd += ["-f", "lavfi", "-t", f"{total:.2f}", "-i", f"sine=f={f}"]
    n, parts, start = len(scenes), [], 0.0
    for k, (d, _, _) in enumerate(scenes):
        ms = int((start + PRE) * 1000)
        parts.append(f"[{k + 1}:a]aresample=44100,adelay={ms}|{ms}[v{k}]")
        start += d
    vs = "".join(f"[v{k}]" for k in range(n))
    ms_in = "".join(f"[{n + 1 + j}:a]" for j in range(5))
    flt = ";".join(parts) + f";{vs}amix=inputs={n}:normalize=0:duration=longest[voz];" \
        f"{ms_in}amix=inputs=5:normalize=0,volume=0.05,tremolo=f=0.25:d=0.5,lowpass=f=900,afade=t=in:d=1.5," \
        f"afade=t=out:st={total - 2.5:.2f}:d=2.5[musica];[voz][musica]amix=inputs=2:normalize=0,alimiter=limit=0.95[a]"
    tmpout = outp + ".tmp.mp4"
    subprocess.run(cmd + ["-filter_complex", flt, "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac",
                          "-b:a", "160k", "-t", f"{total:.2f}", tmpout], check=True)
    os.replace(tmpout, outp)
    print("pronto:", outp, f"{total:.1f}s")

if __name__ == "__main__":
    main()
