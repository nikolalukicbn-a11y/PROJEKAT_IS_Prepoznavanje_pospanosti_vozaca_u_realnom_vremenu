#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SKRIPTA 6: DETEKCIJA POSPANOSTI U REALNOM VREMENU (WEBCAM)

- Koristi istrenirani YOLOv8s model (best.pt)
- Prikaz: slika sa kamere + bočni panel sa stanjem vozača, nivoom umora,
  istorijom poslednjih 30 frejmova, FPS-om i vremenom obrade
- Pametni alarm: pali se tek kad je više od 70% od poslednjih 30 frejmova
  "pospan" (kao u dokumentaciji), pa treptaj ne pali alarm

Kontrole:
    Q / Esc  izlaz
    S        snimi screenshot (realtime_results/)
    F        ceo ekran uključi / isključi
    M        zvuk alarma uključi / isključi
"""

import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

# ============================================================
# KONFIGURACIJA
# ============================================================
CONF_THRESHOLD = 0.55
AGNOSTIC_NMS = True
IOU_THRESHOLD = 0.5
MAX_DET = 1
TARGET_FPS = 50
CAMERA_ID = 0

WINDOW_FRAMES = 30      # koliko poslednjih frejmova pamtimo (30 frejmova ≈ 0,6 s pri 50 FPS)
ALARM_ON = 0.70         # alarm se pali kad je udeo "pospan" frejmova veći od ovoga
ALARM_OFF = 0.50        # i gasi kad padne ispod ovoga (da ne treperi na granici)
KEEP_BOX_FRAMES = 5     # koliko frejmova zadržavamo okvir kad model na trenutak izgubi lice
BOX_SMOOTHING = 0.5     # 0 = bez umirivanja okvira, bliže 1 = mirniji, ali sporiji okvir

MIRROR = True           # prikaz kao u ogledalu (prirodnije za osobu ispred kamere)
SOUND = True            # zvučni signal kad je alarm uključen

VIDEO_W, VIDEO_H = 960, 720   # veličina slike sa kamere u prozoru
PANEL_W = 400                 # širina bočnog panela

CLASS_NAMES = {0: 'POSPAN', 1: 'BUDAN'}
WINDOW_TITLE = 'Detekcija pospanosti - YOLOv8s'

OUTPUT_DIR = Path('realtime_results')
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# BOJE (RGB) – iste kao u prezentaciji
# ============================================================
PANEL = (19, 27, 54)
CARD = (26, 35, 68)
LINE = (42, 53, 96)
NIGHT = (11, 16, 32)
PAPER = (244, 241, 234)
BODY = (185, 194, 217)
MUTED = (143, 155, 186)
AMBER = (255, 181, 71)
RED = (255, 90, 95)
GREEN = (61, 220, 151)

STATE_COLOR = {0: RED, 1: GREEN, None: LINE}


# ============================================================
# FONTOVI (sa podrškom za č, ć, š, ž, đ)
# ============================================================
FONT_FILES = {
    True: ['fonts/Inter-Bold.ttf', 'C:/Windows/Fonts/segoeuib.ttf', 'C:/Windows/Fonts/arialbd.ttf',
           '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
           '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf'],
    False: ['fonts/Inter-Regular.ttf', 'C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf',
            '/System/Library/Fonts/Supplemental/Arial.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'arial.ttf', 'DejaVuSans.ttf'],
}
_font_cache = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _font_cache:
        found = None
        for name in FONT_FILES[bold]:
            try:
                found = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        _font_cache[key] = found or ImageFont.load_default(size=size)
    return _font_cache[key]


# ============================================================
# POMOĆNE KLASE
# ============================================================
class BoxSmoother:
    """Umiruje okvir oko lica da ne podrhtava iz frejma u frejm."""

    def __init__(self, alpha=BOX_SMOOTHING):
        self.alpha = alpha
        self.box = None

    def update(self, box):
        box = np.array(box, dtype=np.float32)
        if self.box is None:
            self.box = box
        else:
            self.box = self.alpha * self.box + (1 - self.alpha) * box
        return tuple(self.box)

    def reset(self):
        self.box = None


class Beeper:
    """Kratak zvučni signal dok traje alarm (ne blokira prikaz)."""

    def __init__(self, enabled=SOUND):
        self.enabled = enabled
        self._last = 0.0

    def tick(self, alarm):
        if not (alarm and self.enabled):
            return
        now = time.monotonic()
        if now - self._last < 0.7:
            return
        self._last = now
        threading.Thread(target=self._beep, daemon=True).start()

    @staticmethod
    def _beep():
        try:
            import winsound
            winsound.Beep(1800, 250)
        except Exception:
            sys.stdout.write('\a')
            sys.stdout.flush()


# ============================================================
# MODEL
# ============================================================
def find_model():
    runs_dir = Path('runs/detect')
    if runs_dir.exists():
        for subdir in sorted(runs_dir.iterdir(), reverse=True):
            best = subdir / 'weights' / 'best.pt'
            if best.exists():
                return best

    for pt in Path('.').glob('best.pt'):
        return pt

    return None


def parse_detection(results):
    """Vraća (klasa, sigurnost, (x1, y1, x2, y2)) za najsigurniju detekciju, ili None."""
    boxes = results[0].boxes
    if len(boxes) == 0:
        return None
    i = int(boxes.conf.argmax())
    x1, y1, x2, y2 = boxes.xyxy[i].tolist()
    return int(boxes.cls[i]), float(boxes.conf[i]), (x1, y1, x2, y2)


# ============================================================
# CRTANJE
# ============================================================
def text_size(d, text, fnt):
    l, t, r, b = d.textbbox((0, 0), text, font=fnt)
    return r - l, b - t


def chip(d, x, y, text, fnt, fg, bg, dot=None, pad_x=14, pad_y=8):
    """Zaobljena oznaka sa tekstom; vraća njenu visinu."""
    tw, th = text_size(d, text, fnt)
    dot_w = 18 if dot else 0
    h = th + 2 * pad_y + 4
    d.rounded_rectangle([x, y, x + tw + 2 * pad_x + dot_w, y + h], radius=h // 2, fill=bg)
    if dot:
        cy = y + h / 2
        d.ellipse([x + pad_x, cy - 5, x + pad_x + 10, cy + 5], fill=dot)
    d.text((x + pad_x + dot_w, y + pad_y), text, font=fnt, fill=fg)
    return h


def bar(d, x, y, w, h, value, color, track=LINE):
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=track)
    fill_w = max(h, int(w * min(max(value, 0.0), 1.0)))
    if value > 0:
        d.rounded_rectangle([x, y, x + fill_w, y + h], radius=h // 2, fill=color)


def face_corners(d, x1, y1, x2, y2, color):
    """Okvir u stilu kamere: tanka linija + debeli uglovi."""
    d.rectangle([x1, y1, x2, y2], outline=color, width=2)
    k = int(min(x2 - x1, y2 - y1) * 0.22)
    t = 6
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        d.line([(cx, cy), (cx + dx * k, cy)], fill=color, width=t)
        d.line([(cx, cy), (cx, cy + dy * k)], fill=color, width=t)


def fatigue_color(f):
    if f >= ALARM_ON:
        return RED
    if f >= 0.4:
        return AMBER
    return GREEN


def draw_video_hud(d, det, box, scale, alarm, fatigue):
    sx, sy = scale
    chip(d, 20, 20, 'UŽIVO', font(17, True), PAPER, NIGHT, dot=RED)

    if det is not None and box is not None:
        cls, conf, _ = det
        x1, y1, x2, y2 = box
        x1, x2, y1, y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
        if MIRROR:
            x1, x2 = VIDEO_W - x2, VIDEO_W - x1
        color = STATE_COLOR[cls]
        face_corners(d, x1, y1, x2, y2, color)

        label = f'{CLASS_NAMES[cls]}  {conf * 100:.0f}%'
        fnt = font(22, True)
        tw, th = text_size(d, label, fnt)
        lx = int(min(max(x1, 10), VIDEO_W - tw - 40))
        ly = int(y1 - th - 30) if y1 - th - 30 > 64 else int(y2 + 12)
        chip(d, lx, ly, label, fnt, NIGHT, color)

    if alarm:
        top = VIDEO_H - 130
        d.rounded_rectangle([24, top, VIDEO_W - 24, VIDEO_H - 24], radius=20, fill=RED)
        d.text((52, top + 16), 'PROBUDI SE!', font=font(44, True), fill=NIGHT)
        d.text((52, top + 70), f'Umor {fatigue * 100:.0f}% u poslednjih {WINDOW_FRAMES} frejmova',
               font=font(20), fill=NIGHT)


def draw_panel(d, det, history, fatigue, alarm, fps, infer_ms, sound_on):
    L, R = VIDEO_W + 20, VIDEO_W + PANEL_W - 20
    x = L + 20
    inner_w = R - L - 40

    d.text((L + 4, 26), 'DETEKCIJA POSPANOSTI', font=font(15, True), fill=AMBER)
    d.text((L + 4, 48), 'YOLOv8s · uživo', font=font(26, True), fill=PAPER)

    # --- stanje vozača ---
    top, bottom = 104, 262
    d.rounded_rectangle([L, top, R, bottom], radius=18, fill=CARD,
                        outline=RED if alarm else None, width=3 if alarm else 0)
    d.text((x, top + 18), 'STANJE VOZAČA', font=font(14, True), fill=MUTED)
    if det is None:
        d.text((x, top + 48), 'TRAŽIM LICE', font=font(36, True), fill=MUTED)
        d.text((x, top + 100), 'Pogledaj pravo u kameru', font=font(17), fill=BODY)
    else:
        cls, conf, _ = det
        d.text((x, top + 40), CLASS_NAMES[cls], font=font(54, True), fill=STATE_COLOR[cls])
        d.text((x, top + 110), 'Sigurnost modela', font=font(16), fill=BODY)
        pct = f'{conf * 100:.0f}%'
        pw, _ = text_size(d, pct, font(16, True))
        d.text((R - 20 - pw, top + 110), pct, font=font(16, True), fill=PAPER)
        bar(d, x, top + 136, inner_w, 8, conf, STATE_COLOR[cls])

    # --- nivo umora ---
    top, bottom = 278, 488
    d.rounded_rectangle([L, top, R, bottom], radius=18, fill=CARD)
    d.text((x, top + 18), 'NIVO UMORA', font=font(14, True), fill=MUTED)
    sub = f'poslednjih {WINDOW_FRAMES} frejmova'
    sw, _ = text_size(d, sub, font(13))
    d.text((R - 20 - sw, top + 19), sub, font=font(13), fill=MUTED)
    col = fatigue_color(fatigue)
    d.text((x, top + 40), f'{fatigue * 100:.0f}%', font=font(54, True), fill=col)
    state = 'ALARM' if alarm else ('pažnja' if fatigue >= 0.4 else 'sve u redu')
    stw, _ = text_size(d, state, font(18, True))
    d.text((R - 20 - stw, top + 70), state, font=font(18, True), fill=col)

    by = top + 112
    bar(d, x, by, inner_w, 12, fatigue, col)
    tx = x + int(inner_w * ALARM_ON)
    d.line([(tx, by - 6), (tx, by + 18)], fill=PAPER, width=2)
    d.text((tx - 44, by + 20), f'prag {ALARM_ON * 100:.0f}%', font=font(12), fill=MUTED)

    # traka istorije: zeleno = budan, crveno = pospan, sivo = nema lica
    cells = list(history)[-WINDOW_FRAMES:]
    cells = [None] * (WINDOW_FRAMES - len(cells)) + cells
    gap = 2
    cw = (inner_w - gap * (WINDOW_FRAMES - 1)) / WINDOW_FRAMES
    cy = top + 160
    for i, s in enumerate(cells):
        cx = x + i * (cw + gap)
        d.rounded_rectangle([cx, cy, cx + cw, cy + 26], radius=3, fill=STATE_COLOR[s])

    # --- brzina ---
    top, bottom = 504, 604
    half = (R - L - 16) // 2
    for i, (label, value) in enumerate((('FPS', f'{fps:.0f}'), ('ms po slici', f'{infer_ms:.1f}'))):
        cl = L + i * (half + 16)
        d.rounded_rectangle([cl, top, cl + half, bottom], radius=18, fill=CARD)
        d.text((cl + 20, top + 16), label, font=font(14, True), fill=MUTED)
        d.text((cl + 20, top + 38), value, font=font(36, True), fill=PAPER)

    # --- kontrole ---
    d.text((L + 4, 636), 'Q izlaz   ·   S snimak   ·   F ceo ekran', font=font(14), fill=MUTED)
    d.text((L + 4, 660), f'M zvuk alarma: {"uključen" if sound_on else "isključen"}', font=font(14), fill=MUTED)


def render(frame, det, box, history, fatigue, alarm, fps, infer_ms, sound_on, t):
    fh, fw = frame.shape[:2]
    vid = cv2.resize(frame, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LINEAR)
    if MIRROR:
        vid = cv2.flip(vid, 1)
    if alarm:  # crveno pulsiranje preko slike
        pulse = 0.5 + 0.5 * math.sin(t * 8)
        tint = np.empty_like(vid)
        tint[:] = RED[::-1]
        vid = cv2.addWeighted(vid, 1.0, tint, 0.10 + 0.18 * pulse, 0)

    canvas = np.empty((VIDEO_H, VIDEO_W + PANEL_W, 3), dtype=np.uint8)
    canvas[:, :VIDEO_W] = vid
    canvas[:, VIDEO_W:] = PANEL[::-1]

    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    draw_video_hud(d, det, box, (VIDEO_W / fw, VIDEO_H / fh), alarm, fatigue)
    draw_panel(d, det, history, fatigue, alarm, fps, infer_ms, sound_on)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# ============================================================
# GLAVNA PETLJA
# ============================================================
def main():
    print("=" * 60)
    print("SKRIPTA 6: DETEKCIJA POSPANOSTI U REALNOM VREMENU")
    print("=" * 60)

    model_path = find_model()
    if model_path is None:
        print("❌ Nema modela! Pokreni prvo 02_trening.py ili importuj best.pt")
        sys.exit(1)

    print(f"📁 Model: {model_path}")
    print(f"🎯 Target: {TARGET_FPS} FPS")

    model = YOLO(model_path)

    print("\n📷 Otvaram kameru...")
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("❌ Ne mogu da otvorim kameru!")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 50)

    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"   Kamera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {actual_fps:.0f} FPS")

    print("\n⚙️ Kontrole:")
    print("   Q / Esc = izlaz")
    print("   S = snimi screenshot")
    print("   F = ceo ekran")
    print("   M = zvuk alarma uključi / isključi")
    print("=" * 60)

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, VIDEO_W + PANEL_W, VIDEO_H)

    history = deque(maxlen=WINDOW_FRAMES)
    smoother = BoxSmoother()
    beeper = Beeper()
    alarm = False
    alarm_count = 0
    fullscreen = False
    last_det, missed = None, 0

    frame_count = 0
    fps_history = []
    fps_start = time.perf_counter()
    fps_counter = 0
    current_fps = 0.0
    infer_ms = 0.0
    t0 = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Greška pri čitanju frame-a")
            break

        frame_count += 1
        fps_counter += 1

        results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, agnostic_nms=AGNOSTIC_NMS,
                        max_det=MAX_DET, verbose=False)
        infer_ms = 0.8 * infer_ms + 0.2 * results[0].speed.get('inference', 0.0)

        det = parse_detection(results)
        if det is not None:
            last_det, missed = det, 0
            box = smoother.update(det[2])
            history.append(det[0])
        else:
            missed += 1
            history.append(None)
            if missed > KEEP_BOX_FRAMES:
                last_det = None
                smoother.reset()
            box = smoother.box

        # pametni alarm: udeo "pospan" frejmova u poslednjih WINDOW_FRAMES
        fatigue = sum(1 for s in history if s == 0) / WINDOW_FRAMES
        if not alarm and fatigue > ALARM_ON:
            alarm = True
            alarm_count += 1
        elif alarm and fatigue < ALARM_OFF:
            alarm = False
        beeper.tick(alarm)

        now = time.perf_counter()
        elapsed = now - fps_start
        if elapsed >= 1.0:
            current_fps = fps_counter / elapsed
            fps_history.append(current_fps)
            fps_counter = 0
            fps_start = now

        display = render(frame, last_det, box, history, fatigue, alarm, current_fps, infer_ms,
                         beeper.enabled, now - t0)
        cv2.imshow(WINDOW_TITLE, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('s'), ord('S')):
            path = OUTPUT_DIR / f'screenshot_{frame_count:06d}.png'
            cv2.imwrite(str(path), display)
            print(f"📸 Sačuvano: {path}")
        elif key in (ord('f'), ord('F')):
            fullscreen = not fullscreen
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key in (ord('m'), ord('M')):
            beeper.enabled = not beeper.enabled
            print(f"🔔 Zvuk alarma: {'uključen' if beeper.enabled else 'isključen'}")

        if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:  # prozor zatvoren na X
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print("📊 STATISTIKA SESIJE")
    print("=" * 60)
    print(f"  Ukupno frame-ova: {frame_count}")
    print(f"  Broj alarma:      {alarm_count}")

    if fps_history:
        avg_fps = np.mean(fps_history)
        print(f"  Prosečan FPS:     {avg_fps:.1f}")
        print(f"  Min FPS:          {min(fps_history):.1f}")
        print(f"  Max FPS:          {max(fps_history):.1f}")
        target_hit = sum(1 for f in fps_history if f >= TARGET_FPS)
        print(f"  Iznad {TARGET_FPS} FPS:  {target_hit}/{len(fps_history)} ({target_hit/len(fps_history)*100:.0f}%)")

    print("=" * 60)


if __name__ == "__main__":
    main()
