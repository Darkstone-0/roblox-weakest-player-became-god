import json
import math
import os
import random
import subprocess
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance

BASE_DIR = "/home/antigravity/roblox_movie"
ASSET_DIR = os.path.join(BASE_DIR, "assets")
AUDIO_PATH = os.path.join(BASE_DIR, "audio", "master_audio.wav")
MANIFEST_PATH = os.path.join(BASE_DIR, "manifest.json")
OUT_VIDEO = os.path.join(BASE_DIR, "output", "the_weakest_player_became_god.mp4")

W, H = 1280, 720
FPS = 24

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

def load_font(path, size):
    return ImageFont.truetype(path, size)

F_TITLE_LG = load_font(FONT_BOLD, 66)
F_TITLE_MD = load_font(FONT_BOLD, 42)
F_TITLE_SM = load_font(FONT_BOLD, 28)
F_CHAP_TAG = load_font(FONT_MONO, 24)
F_CHAP_TTL = load_font(FONT_BOLD, 60)
F_SUB_ROLE = load_font(FONT_MONO, 19)
F_SUB_TEXT = load_font(FONT_BOLD, 28)
F_SYS_HDR  = load_font(FONT_MONO, 22)
F_SYS_BIG  = load_font(FONT_BOLD, 40)
F_SYS_MED  = load_font(FONT_BOLD, 29)
F_SYS_SM   = load_font(FONT_MONO, 20)
F_HUD_LVL  = load_font(FONT_MONO, 34)
F_HUD_XP   = load_font(FONT_MONO, 22)
F_END_BIG  = load_font(FONT_BOLD, 76)
F_END_SUB  = load_font(FONT_BOLD, 30)
F_END_BTN  = load_font(FONT_BOLD, 32)


# ============================================================
# LOAD & PRE-PROCESS BASE IMAGES
# ============================================================

print("Loading base Roblox GFX assets...")
RAW_DUNGEON = Image.open(os.path.join(ASSET_DIR, "s1_dungeon_walk.jpg")).convert("RGB")
RAW_COURT   = Image.open(os.path.join(ASSET_DIR, "s1_players_laugh.jpg")).convert("RGB")
RAW_WAKE    = Image.open(os.path.join(ASSET_DIR, "s3_wake_room.jpg")).convert("RGB")
RAW_VILLAIN = Image.open(os.path.join(ASSET_DIR, "s6_villain_silhouette.jpg")).convert("RGB")

SRC_W, SRC_H = RAW_DUNGEON.size  # 1344 x 756

# Precompute subtle dark vignette mask
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
nx = (xx - W * 0.5) / (W * 0.5)
ny = (yy - H * 0.5) / (H * 0.5)
RAD = np.sqrt(nx * nx + ny * ny)
VIGNETTE = np.clip(1.0 - 0.52 * (RAD ** 2.1), 0.15, 1.0)[..., None]


def ease_in_out(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t):
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def crop_cam(img, cx, cy, zoom=1.0, shake_x=0.0, shake_y=0.0):
    """Crop from source image centered at (cx, cy) with zoom factor, return 1280x720 RGB PIL Image."""
    sw, sh = img.size
    vw = sw / zoom
    vh = sh / zoom
    x0 = cx - vw * 0.5 + shake_x
    y0 = cy - vh * 0.5 + shake_y
    x0 = max(0.0, min(sw - vw, x0))
    y0 = max(0.0, min(sh - vh, y0))
    return img.resize((W, H), Image.Resampling.BILINEAR, box=(x0, y0, x0 + vw, y0 + vh))


def src_to_screen(px, py, sw, sh, cx, cy, zoom=1.0, shake_x=0.0, shake_y=0.0):
    """Map source pixel (px, py) to screen coordinates (sx, sy)."""
    vw = sw / zoom
    vh = sh / zoom
    x0 = max(0.0, min(sw - vw, cx - vw * 0.5 + shake_x))
    y0 = max(0.0, min(sh - vh, cy - vh * 0.5 + shake_y))
    return (px - x0) * (W / vw), (py - y0) * (H / vh)


def grade_np(img, tint=(1.0, 1.0, 1.0), brightness=1.0, contrast=1.0, saturation=1.0, vig=0.6):
    arr = np.asarray(img, dtype=np.float32)
    if saturation != 1.0:
        lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
        arr = lum + (arr - lum) * saturation
    if contrast != 1.0:
        arr = (arr - 127.5) * contrast + 127.5
    arr[..., 0] *= tint[0] * brightness
    arr[..., 1] *= tint[1] * brightness
    arr[..., 2] *= tint[2] * brightness
    if vig > 0:
        vm = 1.0 - (1.0 - VIGNETTE) * vig
        arr *= vm
    return np.clip(arr, 0, 255).astype(np.uint8)


def add_glow_circle(overlay_arr, cx, cy, radius, color, intensity=1.0):
    """Add fast additive radial bloom onto float32 RGB array."""
    r = max(4, int(radius))
    x0, x1 = max(0, int(cx) - r), min(W, int(cx) + r)
    y0, y1 = max(0, int(cy) - r), min(H, int(cy) + r)
    if x1 <= x0 or y1 <= y0:
        return
    gy, gx = np.ogrid[y0:y1, x0:x1]
    dist2 = (gx - cx) ** 2 + (gy - cy) ** 2
    sigma2 = (r * 0.36) ** 2
    g = np.exp(-dist2 / (2.0 * sigma2)).astype(np.float32) * intensity
    overlay_arr[y0:y1, x0:x1, 0] += g * color[0]
    overlay_arr[y0:y1, x0:x1, 1] += g * color[1]
    overlay_arr[y0:y1, x0:x1, 2] += g * color[2]


def draw_glow_eye_pair(draw, glow_arr, p1, p2, color=(0, 210, 255), intensity=1.0, scale=1.0, streak=True):
    for (ex, ey) in (p1, p2):
        add_glow_circle(glow_arr, ex, ey, 34 * scale, color, 0.78 * intensity)
        add_glow_circle(glow_arr, ex, ey, 11 * scale, (255, 255, 255), 0.72 * intensity)
        if streak:
            sw = int(34 * scale * (0.85 + 0.25 * intensity))
            sh = max(2, int(2.6 * scale))
            draw.ellipse([ex - sw, ey - sh, ex + sw, ey + sh], fill=(color[0], color[1], color[2], int(140 * min(1.0, intensity))))
            draw.ellipse([ex - sw // 2, ey - max(1, sh // 2), ex + sw // 2, ey + max(1, sh // 2)], fill=(255, 255, 255, int(195 * min(1.0, intensity))))


def draw_lightning_bolt(draw, x0, y0, x1, y1, color=(80, 220, 255), width=3, segs=12, jitter=26, seed=1):
    rng = random.Random(seed)
    pts = [(x0, y0)]
    for i in range(1, segs):
        f = i / segs
        px = x0 + (x1 - x0) * f + rng.uniform(-jitter, jitter)
        py = y0 + (y1 - y0) * f + rng.uniform(-jitter, jitter) * 0.5
        pts.append((px, py))
    pts.append((x1, y1))
    # Outer glow
    draw.line(pts, fill=(color[0], color[1], color[2], 95), width=width * 4, joint="curve")
    draw.line(pts, fill=(color[0], color[1], color[2], 195), width=width * 2, joint="curve")
    draw.line(pts, fill=(245, 252, 255, 245), width=max(1, width - 1), joint="curve")
    # Small fork
    if len(pts) > 5 and rng.random() < 0.7:
        fi = rng.randint(2, len(pts) - 3)
        fx, fy = pts[fi]
        fpts = [(fx, fy),
                (fx + rng.uniform(-45, 45), fy + rng.uniform(-15, 35)),
                (fx + rng.uniform(-85, 85), fy + rng.uniform(10, 75))]
        draw.line(fpts, fill=(color[0], color[1], color[2], 150), width=max(1, width))
        draw.line(fpts, fill=(255, 255, 255, 210), width=1)


# Seeded floating particles
def gen_particles(count, seed=100, mode="embers"):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        out.append({
            "x": rng.uniform(0, W),
            "y": rng.uniform(0, H),
            "vx": rng.uniform(-22, 22) if mode != "streaks" else rng.uniform(-160, 160),
            "vy": rng.uniform(-68, -20) if mode in ("embers", "ash", "mana") else rng.uniform(-40, 40),
            "r": rng.uniform(1.8, 5.2),
            "phase": rng.uniform(0, math.pi * 2),
            "alpha": rng.uniform(0.35, 0.95),
        })
    return out


PARTS_EMBERS = gen_particles(55, 11, "embers")
PARTS_MANA   = gen_particles(70, 22, "mana")
PARTS_ASH    = gen_particles(65, 33, "ash")


def draw_particles(draw, parts, t, color=(255, 170, 60), alpha_mult=1.0, speed=1.0, glow=True):
    for p in parts:
        x = (p["x"] + p["vx"] * t * speed + math.sin(t * 2.2 + p["phase"]) * 14) % W
        y = (p["y"] + p["vy"] * t * speed) % H
        tw = 0.55 + 0.45 * math.sin(t * 4.5 + p["phase"])
        a = int(255 * p["alpha"] * tw * alpha_mult)
        if a <= 4:
            continue
        r = p["r"]
        if glow:
            draw.ellipse([x - r * 2.4, y - r * 2.4, x + r * 2.4, y + r * 2.4], fill=(color[0], color[1], color[2], int(a * 0.28)))
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(min(255, color[0] + 60), min(255, color[1] + 60), min(255, color[2] + 60), a))


# ============================================================
# HOLOGRAPHIC SYSTEM UI, GATES, FLAME & SUBTITLES
# ============================================================

def draw_system_panel(overlay_draw, box, title_hdr, body_lines, accent=(0, 210, 255), progress=1.0, badge=None, stat_bars=False, danger=False, t=0.0):
    """Draw crisp Solo Leveling style translucent floating holographic UI panel."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if progress <= 0.01:
        return
    # Unfold vertically from center
    cy = (y0 + y1) * 0.5
    cur_h = max(10, h * ease_out_cubic(min(1.0, progress)))
    by0, by1 = int(cy - cur_h * 0.5), int(cy + cur_h * 0.5)

    # Outer halo border
    bg_col = (18, 4, 6, 208) if danger else (4, 14, 30, 206)
    overlay_draw.rounded_rectangle([x0 - 6, by0 - 6, x1 + 6, by1 + 6], radius=14, outline=(accent[0], accent[1], accent[2], 70), width=6)
    overlay_draw.rounded_rectangle([x0, by0, x1, by1], radius=12, fill=bg_col, outline=(accent[0], accent[1], accent[2], 225), width=3)

    if progress < 0.45:
        return

    # Subtle scanlines inside
    scan_y = by0 + int(((t * 140) % max(1, cur_h)))
    overlay_draw.line([(x0 + 8, scan_y), (x1 - 8, scan_y)], fill=(accent[0], accent[1], accent[2], 65), width=2)
    for sy in range(by0 + 10, by1 - 6, 12):
        overlay_draw.line([(x0 + 6, sy), (x1 - 6, sy)], fill=(accent[0], accent[1], accent[2], 14), width=1)

    # Corner tech brackets
    cl = 22
    for (cx, cy_p, dx, dy) in [(x0 - 2, by0 - 2, 1, 1), (x1 + 2, by0 - 2, -1, 1), (x0 - 2, by1 + 2, 1, -1), (x1 + 2, by1 + 2, -1, -1)]:
        overlay_draw.line([(cx, cy_p), (cx + cl * dx, cy_p)], fill=(255, 255, 255, 240), width=4)
        overlay_draw.line([(cx, cy_p), (cx, cy_p + cl * dy)], fill=(255, 255, 255, 240), width=4)

    # Danger diagonal hazard bar
    if danger:
        bar_h = 12
        shift = int((t * 60) % 26)
        for hx in range(x0 + 18, x1 - 22, 26):
            sx_l = max(x0 + 14, hx + shift)
            sx_r = min(x1 - 14, hx + 12 + shift)
            if sx_r > sx_l:
                overlay_draw.polygon([(sx_l, by0 + 4), (sx_r, by0 + 4), (max(x0 + 14, sx_r - 8), by0 + bar_h + 4), (max(x0 + 14, sx_l - 8), by0 + bar_h + 4)], fill=(255, 42, 42, 185))
                overlay_draw.polygon([(sx_l, by1 - bar_h - 4), (sx_r, by1 - bar_h - 4), (min(x1 - 14, sx_r + 8), by1 - 4), (min(x1 - 14, sx_l + 8), by1 - 4)], fill=(255, 42, 42, 185))

    # Header bar
    hdr_y = by0 + (28 if danger else 20)
    bbox = overlay_draw.textbbox((0, 0), title_hdr, font=F_SYS_HDR)
    tw = bbox[2] - bbox[0]
    overlay_draw.text(((x0 + x1 - tw) // 2, hdr_y), title_hdr, font=F_SYS_HDR, fill=(accent[0], accent[1], accent[2], 255))
    overlay_draw.line([(x0 + 36, hdr_y + 34), (x1 - 36, hdr_y + 34)], fill=(accent[0], accent[1], accent[2], 140), width=2)

    cur_y = hdr_y + 52
    if badge:
        bw = overlay_draw.textbbox((0, 0), badge, font=F_SYS_SM)[2] + 36
        bx = (x0 + x1 - bw) // 2
        overlay_draw.rounded_rectangle([bx, cur_y, bx + bw, cur_y + 34], radius=6, fill=(accent[0], accent[1], accent[2], 55), outline=(accent[0], accent[1], accent[2], 230), width=2)
        overlay_draw.text((bx + 18, cur_y + 6), badge, font=F_SYS_SM, fill=(255, 240, 140, 255) if not danger else (255, 220, 220, 255))
        cur_y += 50

    for line_text, fnt, col in body_lines:
        bb = overlay_draw.textbbox((0, 0), line_text, font=fnt)
        lw = bb[2] - bb[0]
        lh = bb[3] - bb[1]
        tx = (x0 + x1 - lw) // 2
        overlay_draw.text((tx + 2, cur_y + 2), line_text, font=fnt, fill=(0, 0, 0, 200))
        overlay_draw.text((tx, cur_y), line_text, font=fnt, fill=col)
        cur_y += lh + 18

    if stat_bars:
        cur_y += 8
        stats = [("STR", "1  ->  MAX"), ("AGI", "1  ->  MAX"), ("INT", "1  ->  MAX"), ("LIMIT", "BROKEN")]
        bw = x1 - x0 - 170
        for idx, (label, val) in enumerate(stats):
            sy = cur_y + idx * 34
            overlay_draw.text((x0 + 60, sy), label, font=F_SYS_SM, fill=(180, 235, 255, 255))
            overlay_draw.rounded_rectangle([x0 + 135, sy + 5, x0 + 135 + bw - 140, sy + 21], radius=5, fill=(10, 32, 60, 220), outline=(accent[0], accent[1], accent[2], 170), width=1)
            fill_p = min(1.0, max(0.05, ((t * 0.75) - idx * 0.14)))
            fw = int((bw - 144) * ease_out_cubic(fill_p))
            overlay_draw.rounded_rectangle([x0 + 137, sy + 7, x0 + 137 + max(6, fw), sy + 19], radius=4, fill=(0, 220, 255, 240))
            overlay_draw.text((x0 + 135 + bw - 125, sy), val, font=F_SYS_SM, fill=(255, 245, 160, 255))


def draw_dungeon_gate(img_rgba, close_frac, t=0.0):
    """Draw colossal forged iron & carved stone double doors slamming shut from left & right."""
    draw = ImageDraw.Draw(img_rgba, "RGBA")
    half = W // 2
    door_w = int(half * ease_in_out(min(1.0, close_frac)))
    if door_w <= 2:
        return

    # Left door: [0, door_w], Right door: [W - door_w, W]
    for side in ("L", "R"):
        if side == "L":
            x0, x1 = 0, door_w
            inner_x = x1
        else:
            x0, x1 = W - door_w, W
            inner_x = x0

        # Stone/iron heavy panel
        draw.rectangle([x0, 0, x1, H], fill=(24, 24, 30, 255))
        # Carved dark stone vertical slats
        slat = 85
        for sx in range(x0, x1, slat):
            draw.rectangle([sx, 0, min(x1, sx + 4), H], fill=(12, 12, 16, 255))
            draw.rectangle([min(x1, sx + 5), 0, min(x1, sx + 10), H], fill=(42, 42, 50, 180))
        # Heavy iron crossbars
        for by in (120, 340, 560):
            draw.rectangle([x0, by, x1, by + 48], fill=(38, 38, 44, 255), outline=(65, 65, 74, 255), width=2)
            for rx in range(x0 + 28, x1 - 12, 68):
                draw.ellipse([rx - 7, by + 17, rx + 7, by + 31], fill=(78, 78, 86, 255), outline=(14, 14, 18, 255), width=2)
        # Beveled metallic edge glow from sealing crack
        edge_x = inner_x - 10 if side == "L" else inner_x
        draw.rectangle([edge_x, 0, edge_x + 10, H], fill=(80, 180, 255, int(130 + 90 * close_frac)))

        # Glowing sealing rune sigil near inner edge
        if door_w > 160:
            rcx = inner_x - 120 if side == "L" else inner_x + 120
            rcy = H // 2
            alpha = int(190 * max(0.0, close_frac - 0.25) / 0.75)
            if alpha > 5:
                draw.ellipse([rcx - 75, rcy - 75, rcx + 75, rcy + 75], outline=(0, 200, 255, alpha), width=5)
                draw.ellipse([rcx - 52, rcy - 52, rcx + 52, rcy + 52], outline=(140, 235, 255, alpha), width=2)
                for ang in range(0, 360, 45):
                    ra = math.radians(ang + t * 35 * (1 if side == "L" else -1))
                    px, py = rcx + math.cos(ra) * 63, rcy + math.sin(ra) * 63
                    draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(220, 248, 255, alpha))


def draw_vector_flame(draw, cx, cy, scale=1.0, t=0.0):
    """Draw a vibrant animated glowing vector flame for PART 2? (zero missing emoji risk!)."""
    flick = math.sin(t * 9.0) * 4.5 * scale
    flick2 = math.cos(t * 13.0) * 3.0 * scale
    # Outer red-orange flame
    outer = [
        (cx, cy + 38 * scale),
        (cx - 28 * scale, cy + 20 * scale),
        (cx - 32 * scale, cy - 8 * scale),
        (cx - 14 * scale + flick2, cy - 28 * scale),
        (cx + flick, cy - 52 * scale),
        (cx + 18 * scale - flick2, cy - 24 * scale),
        (cx + 32 * scale, cy - 4 * scale),
        (cx + 26 * scale, cy + 22 * scale),
    ]
    draw.polygon(outer, fill=(255, 72, 18, 255))
    mid = [
        (cx, cy + 34 * scale),
        (cx - 19 * scale, cy + 16 * scale),
        (cx - 18 * scale, cy - 6 * scale),
        (cx + flick * 0.7, cy - 34 * scale),
        (cx + 20 * scale, cy - 2 * scale),
        (cx + 18 * scale, cy + 18 * scale),
    ]
    draw.polygon(mid, fill=(255, 175, 24, 255))
    inner = [
        (cx, cy + 30 * scale),
        (cx - 10 * scale, cy + 14 * scale),
        (cx + flick * 0.4, cy - 16 * scale),
        (cx + 11 * scale, cy + 15 * scale),
    ]
    draw.polygon(inner, fill=(255, 248, 170, 255))


def wrap_text(draw, text, font, max_w):
    words = text.split()
    lines, cur = [], []
    for w in words:
        trial = " ".join(cur + [w])
        if draw.textbbox((0, 0), trial, font=font)[2] <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


ROLE_COLORS = {
    "NARRATOR":       (220, 228, 240),
    "MAIN CHARACTER": (60, 220, 255),
    "PLAYER 1":       (255, 175, 75),
    "PLAYER 2":       (195, 125, 255),
    "TEAM LEADER":    (255, 215, 90),
    "SYSTEM":         (0, 225, 255),
    "VILLAIN":        (255, 58, 68),
}


def draw_subtitle(draw, role, text, alpha=1.0, danger_sys=False):
    if alpha <= 0.02 or not text:
        return
    rcol = (255, 65, 65) if (role == "SYSTEM" and danger_sys) else ROLE_COLORS.get(role, (255, 255, 255))
    lines = wrap_text(draw, text, F_SUB_TEXT, W - 180)
    line_h = 38
    total_h = len(lines) * line_h
    max_lw = max(draw.textbbox((0, 0), ln, font=F_SUB_TEXT)[2] for ln in lines)

    box_w = min(W - 100, max_lw + 64)
    box_h = total_h + 24
    bx0 = (W - box_w) // 2
    by1 = H - 30
    by0 = by1 - box_h

    # Clean semi-transparent cinematic subtitle pill
    draw.rounded_rectangle([bx0, by0, bx0 + box_w, by1], radius=12, fill=(6, 9, 16, int(190 * alpha)), outline=(rcol[0], rcol[1], rcol[2], int(140 * alpha)), width=2)

    # Role tag pill above left-center
    if role:
        rb = draw.textbbox((0, 0), role, font=F_SUB_ROLE)
        rw = rb[2] - rb[0] + 24
        rx0 = (W - rw) // 2
        ry0 = by0 - 24
        draw.rounded_rectangle([rx0, ry0, rx0 + rw, ry0 + 26], radius=6, fill=(10, 14, 24, int(225 * alpha)), outline=(rcol[0], rcol[1], rcol[2], int(230 * alpha)), width=2)
        draw.text((rx0 + 12, ry0 + 3), role, font=F_SUB_ROLE, fill=(rcol[0], rcol[1], rcol[2], int(255 * alpha)))

    cy = by0 + 11
    for ln in lines:
        lw = draw.textbbox((0, 0), ln, font=F_SUB_TEXT)[2]
        tx = (W - lw) // 2
        draw.text((tx + 2, cy + 2), ln, font=F_SUB_TEXT, fill=(0, 0, 0, int(235 * alpha)))
        draw.text((tx, cy), ln, font=F_SUB_TEXT, fill=(255, 255, 255, int(255 * alpha)))
        cy += line_h


def draw_letterbox(draw, height=34, alpha=215):
    draw.rectangle([0, 0, W, height], fill=(0, 0, 0, alpha))
    draw.rectangle([0, H - height, W, H], fill=(0, 0, 0, alpha))


def apply_chromatic_glitch(arr, strength=1.0, seed=1):
    """Apply horizontal scan-slice tear and RGB chromatic aberration."""
    rng = np.random.default_rng(seed)
    out = arr.copy()
    shift = int(12 * strength)
    if shift > 0:
        out[:, :, 0] = np.roll(arr[:, :, 0], shift, axis=1)
        out[:, :, 2] = np.roll(arr[:, :, 2], -shift, axis=1)
    for _ in range(int(7 * strength)):
        ys = int(rng.integers(0, H - 18))
        bh = int(rng.integers(6, 34))
        dx = int(rng.integers(-55, 55) * strength)
        out[ys:ys + bh] = np.roll(out[ys:ys + bh], dx, axis=1)
    return out


# ============================================================
# PER-SHOT FRAME RENDERER
# ============================================================

def render_frame(shot, local_t, global_t):
    kind = shot["kind"]
    dur = shot["dur"]
    p = max(0.0, min(1.0, local_t / max(0.001, dur)))
    ep = ease_in_out(p)
    frame_idx = int(global_t * FPS)

    glow_arr = np.zeros((H, W, 3), dtype=np.float32)
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    show_bars = True
    danger_sub = False

    # --------------------------------------------------------
    # TITLE CARD
    # --------------------------------------------------------
    if kind == "title":
        show_bars = False
        # Moody blended dungeon + villain backdrop
        bg_a = grade_np(crop_cam(RAW_DUNGEON, 675, 420, 1.05 + 0.08 * ep), tint=(0.65, 0.78, 1.15), brightness=0.38, contrast=1.22, vig=0.95)
        bg_b = grade_np(crop_cam(RAW_VILLAIN, 670, 290, 1.05 + 0.06 * ep), tint=(1.1, 0.5, 0.55), brightness=0.32, contrast=1.25, vig=0.95)
        blend = np.clip(bg_a * (0.58 - 0.15 * ep) + bg_b * (0.42 + 0.15 * ep), 0, 255).astype(np.uint8)
        draw_particles(od, PARTS_MANA, global_t, (60, 205, 255), alpha_mult=0.75, speed=1.1)
        draw_particles(od, PARTS_ASH, global_t * 0.8, (255, 70, 60), alpha_mult=0.45, speed=0.8)
        if 0.6 < local_t < 7.2:
            if frame_idx % 14 in (0, 1):
                draw_lightning_bolt(od, 120, 0, 320, 420, (50, 200, 255), width=3, seed=frame_idx)
                draw_lightning_bolt(od, W - 140, 0, W - 360, 390, (255, 60, 60), width=3, seed=frame_idx + 9)
        ta = ease_out_cubic(min(1.0, local_t / 1.1)) * min(1.0, (dur - local_t) / 0.8)
        add_glow_circle(glow_arr, W // 2, H // 2 - 20, 360, (0, 145, 255), 0.35 * ta)
        # Main Title text
        l1 = "THE WEAKEST PLAYER"
        l2 = "BECAME GOD"
        sub = "— A ROBLOX MANHWA STORY —"
        b1 = od.textbbox((0, 0), l1, font=F_TITLE_MD)[2]
        b2 = od.textbbox((0, 0), l2, font=F_TITLE_LG)[2]
        bs = od.textbbox((0, 0), sub, font=F_SUB_ROLE)[2]
        od.text(((W - b1) // 2 + 3, 215 + 3), l1, font=F_TITLE_MD, fill=(0, 0, 0, int(230 * ta)))
        od.text(((W - b1) // 2, 215), l1, font=F_TITLE_MD, fill=(225, 240, 255, int(255 * ta)))
        od.text(((W - b2) // 2 + 4, 275 + 4), l2, font=F_TITLE_LG, fill=(0, 0, 0, int(240 * ta)))
        od.text(((W - b2) // 2, 275), l2, font=F_TITLE_LG, fill=(65, 225, 255, int(255 * ta)))
        od.line([(W // 2 - 240, 368), (W // 2 + 240, 368)], fill=(80, 215, 255, int(200 * ta)), width=3)
        od.text(((W - bs) // 2, 390), sub, font=F_SUB_ROLE, fill=(225, 232, 245, int(225 * ta)))
        # Genre chips
        gtxt = "ACTION   •   FANTASY   •   SYSTEM   •   REVENGE"
        bg = od.textbbox((0, 0), gtxt, font=F_SYS_SM)[2]
        od.text(((W - bg) // 2, 625), gtxt, font=F_SYS_SM, fill=(160, 205, 240, int(195 * ta)))
        base = blend

    # --------------------------------------------------------
    # CHAPTER BUMPERS
    # --------------------------------------------------------
    elif kind == "chapter":
        show_bars = False
        col_name = shot["extra"].get("color", "blue")
        cmap = {
            "blue":   (0, 210, 255),
            "cyan":   (75, 240, 255),
            "orange": (255, 130, 45),
            "red":    (255, 50, 60),
        }
        acc = cmap.get(col_name, (0, 210, 255))
        base = np.full((H, W, 3), (6, 8, 14), dtype=np.uint8)
        ta = ease_out_cubic(min(1.0, local_t / 0.45)) * min(1.0, (dur - local_t) / 0.45)
        add_glow_circle(glow_arr, W // 2, H // 2, 380, acc, 0.38 * ta)
        draw_particles(od, PARTS_MANA, global_t, acc, alpha_mult=0.65 * ta, speed=1.4)
        lbl = shot["extra"].get("label", "SCENE")
        ttl = shot["extra"].get("title", "")
        bl = od.textbbox((0, 0), lbl, font=F_CHAP_TAG)[2]
        bt = od.textbbox((0, 0), ttl, font=F_CHAP_TTL)[2]
        line_w = int(280 * ease_out_cubic(min(1.0, local_t / 0.6)))
        od.line([(W // 2 - line_w, 330), (W // 2 + line_w, 330)], fill=(acc[0], acc[1], acc[2], int(230 * ta)), width=3)
        od.text(((W - bl) // 2, 282), lbl, font=F_CHAP_TAG, fill=(acc[0], acc[1], acc[2], int(255 * ta)))
        od.text(((W - bt) // 2 + 3, 355 + 3), ttl, font=F_CHAP_TTL, fill=(0, 0, 0, int(230 * ta)))
        od.text(((W - bt) // 2, 355), ttl, font=F_CHAP_TTL, fill=(245, 248, 255, int(255 * ta)))

    # --------------------------------------------------------
    # SCENE 1
    # --------------------------------------------------------
    elif kind == "s1_walk":
        bob = math.sin(local_t * 4.8) * 5.0
        zoom = 1.02 + 0.14 * ep
        im = crop_cam(RAW_DUNGEON, 672, 415 + bob, zoom)
        base = grade_np(im, tint=(1.04, 0.96, 0.88), brightness=0.96, contrast=1.10, vig=0.72)
        # flickering torches
        for (tx, ty) in [(235, 165), (1140, 145), (520, 315), (995, 300)]:
            sx, sy = src_to_screen(tx, ty, SRC_W, SRC_H, 672, 415 + bob, zoom)
            flick = 0.8 + 0.25 * math.sin(global_t * 11.0 + tx)
            add_glow_circle(glow_arr, sx, sy, 120 * flick, (255, 135, 35), 0.34 * flick)
        draw_particles(od, PARTS_EMBERS, global_t, (255, 175, 65), alpha_mult=0.85, speed=0.9)

    elif kind == "s1_laugh_wide":
        zoom = 1.0 + 0.10 * ep
        im = crop_cam(RAW_COURT, 690, 395, zoom)
        base = grade_np(im, tint=(1.04, 0.99, 0.92), brightness=1.0, contrast=1.08, vig=0.58)
        draw_particles(od, PARTS_EMBERS, global_t * 0.4, (255, 235, 180), alpha_mult=0.45, speed=0.4)

    elif kind == "s1_p1":
        zoom = 1.85 + 0.22 * ep
        sx = math.sin(global_t * 14.0) * 2.5
        im = crop_cam(RAW_COURT, 610, 325, zoom, shake_x=sx)
        base = grade_np(im, tint=(1.06, 0.95, 0.86), brightness=1.02, contrast=1.12, vig=0.7)

    elif kind == "s1_p2":
        zoom = 1.85 + 0.22 * ep
        im = crop_cam(RAW_COURT, 1055, 330, zoom)
        base = grade_np(im, tint=(1.0, 0.92, 1.12), brightness=1.0, contrast=1.14, vig=0.72)
        sx, sy = src_to_screen(1145, 230, SRC_W, SRC_H, 1055, 330, zoom)
        add_glow_circle(glow_arr, sx, sy, 95, (165, 95, 255), 0.5 + 0.2 * math.sin(global_t * 7))

    elif kind == "s1_mc_vow":
        zoom = 2.05 + 0.35 * ep
        im = crop_cam(RAW_DUNGEON, 668, 320, zoom)
        base = grade_np(im, tint=(0.76, 0.88, 1.08), brightness=0.80, contrast=1.28, saturation=0.78, vig=0.92)
        e1 = src_to_screen(648, 307, SRC_W, SRC_H, 668, 320, zoom)
        e2 = src_to_screen(681, 307, SRC_W, SRC_H, 668, 320, zoom)
        gl = ease_in_out(max(0.0, (p - 0.35) / 0.65)) * 0.55
        if gl > 0.04:
            draw_glow_eye_pair(od, glow_arr, e1, e2, (80, 210, 255), intensity=gl, scale=0.85, streak=False)
        draw_particles(od, PARTS_MANA, global_t, (90, 195, 255), alpha_mult=0.45, speed=0.6)

    # --------------------------------------------------------
    # SCENE 2: THE BETRAYAL
    # --------------------------------------------------------
    elif kind == "s2_enter":
        zoom = 1.0 + 0.14 * ep
        im = crop_cam(RAW_DUNGEON, 672, 390, zoom)
        base = grade_np(im, tint=(0.82, 0.88, 1.02), brightness=0.78, contrast=1.18, saturation=0.82, vig=0.85)
        draw_particles(od, PARTS_ASH, global_t, (180, 205, 235), alpha_mult=0.5, speed=0.55)

    elif kind == "s2_leader":
        zoom = 1.9 + 0.2 * ep
        im = crop_cam(RAW_COURT, 825, 290, zoom)
        base = grade_np(im, tint=(1.02, 0.94, 0.84), brightness=0.92, contrast=1.20, vig=0.78)

    elif kind == "s2_walk_deep":
        bob = math.sin(local_t * 5.2) * 6.0
        zoom = 1.18 + 0.32 * ep
        im = crop_cam(RAW_DUNGEON, 672, 395 + bob, zoom)
        base = grade_np(im, tint=(0.68, 0.78, 0.96), brightness=0.66, contrast=1.24, saturation=0.7, vig=0.92)
        draw_particles(od, PARTS_ASH, global_t, (160, 190, 235), alpha_mult=0.55, speed=0.7)

    elif kind == "s2_gate_slam":
        # Colossal gates slamming shut violently!
        close_f = ease_out_cubic(min(1.0, local_t / 0.85)) * 0.74
        impact_t = local_t - 0.82
        shk = 24.0 * math.exp(-abs(impact_t) * 6.5) if local_t > 0.75 else 0.0
        sx = math.sin(global_t * 55.0) * shk
        sy = math.cos(global_t * 48.0) * shk
        zoom = 1.65 + 0.28 * ep
        im = crop_cam(RAW_DUNGEON, 670, 325, zoom, shake_x=sx, shake_y=sy)
        base = grade_np(im, tint=(0.72, 0.84, 1.06), brightness=0.72, contrast=1.26, vig=0.9)
        draw_dungeon_gate(overlay, close_f, global_t)
        if 0.72 < local_t < 1.35:
            draw_particles(od, PARTS_EMBERS, global_t * 2.5, (140, 225, 255), alpha_mult=1.0, speed=3.2)

    elif kind == "s2_leader_cold":
        close_f = 0.76 + 0.24 * ease_in_out(min(1.0, max(0.0, (local_t - 0.6) / (dur - 0.9))))
        zoom = 2.0 + 0.22 * ep
        im = crop_cam(RAW_COURT, 835, 265, zoom)
        base = grade_np(im, tint=(0.82, 0.85, 0.95), brightness=0.72, contrast=1.32, saturation=0.72, vig=0.88)
        draw_dungeon_gate(overlay, close_f, global_t)

    elif kind == "blackout":
        show_bars = False
        base = np.zeros((H, W, 3), dtype=np.uint8)
        # faint rhythmic heartbeat pulse vignette in dark blue
        hb = (math.sin(local_t * 4.8) ** 12) * max(0.0, 1.0 - p * 0.7)
        if hb > 0.05:
            add_glow_circle(glow_arr, W // 2, H // 2, 420, (30, 80, 150), hb * 0.22)

    # --------------------------------------------------------
    # SCENE 3: THE SYSTEM
    # --------------------------------------------------------
    elif kind == "s3_wake":
        zoom = 1.02 + 0.16 * ep
        im = crop_cam(RAW_WAKE, 672, 415, zoom)
        base = grade_np(im, tint=(0.88, 0.96, 1.12), brightness=0.92, contrast=1.14, vig=0.78)
        draw_particles(od, PARTS_MANA, global_t, (70, 210, 255), alpha_mult=0.75, speed=0.85)
        # eyelid blink open effect in first 2.2 seconds!
        if local_t < 2.2:
            open_f = ease_in_out(local_t / 2.2)
            # blink once around 0.7s
            if 0.65 < local_t < 0.95:
                open_f *= 0.25 + 0.75 * abs(local_t - 0.8) / 0.15
            lid_h = int((H * 0.5) * (1.0 - open_f))
            if lid_h > 0:
                od.rectangle([0, 0, W, lid_h], fill=(0, 0, 0, 255))
                od.rectangle([0, H - lid_h, W, H], fill=(0, 0, 0, 255))

    elif kind == "s3_sys_boot":
        zoom = 1.15 + 0.08 * ep
        im = crop_cam(RAW_WAKE, 668, 390, zoom)
        base = grade_np(im, tint=(0.72, 0.92, 1.22), brightness=0.86, contrast=1.22, vig=0.8)
        add_glow_circle(glow_arr, W // 2, 240, 380, (0, 195, 255), 0.35 + 0.2 * math.sin(global_t * 6))
        draw_particles(od, PARTS_MANA, global_t, (0, 225, 255), alpha_mult=0.9, speed=1.3)
        prog = ease_out_cubic(min(1.0, (local_t - 0.4) / 1.4))
        draw_system_panel(
            od, (260, 120, 1020, 420),
            "[ SYSTEM INITIALIZING... ]",
            [("LINKING TO HOST SOUL...", F_SYS_MED, (210, 245, 255, 255)),
             ("STATUS: 100% COMPATIBLE", F_SYS_SM, (90, 235, 255, 235))],
            accent=(0, 215, 255), progress=prog, t=global_t
        )
        if 0.3 < local_t < 0.7:
            fl = (1.0 - abs(local_t - 0.48) / 0.22)
            base = np.clip(base.astype(np.float32) + fl * np.array([60, 140, 200]), 0, 255).astype(np.uint8)

    elif kind == "s3_sys_msg1":
        zoom = 1.22 + 0.06 * ep
        im = crop_cam(RAW_WAKE, 668, 385, zoom)
        base = grade_np(im, tint=(0.70, 0.90, 1.22), brightness=0.78, contrast=1.22, vig=0.82)
        add_glow_circle(glow_arr, W // 2, 260, 390, (0, 190, 255), 0.36)
        draw_particles(od, PARTS_MANA, global_t, (40, 220, 255), alpha_mult=0.85, speed=1.1)
        full_msg = "Congratulations! You have been selected."
        n_chars = int(len(full_msg) * min(1.0, local_t / 1.6))
        draw_system_panel(
            od, (230, 125, 1050, 430),
            "[ SYSTEM NOTIFICATION ]",
            [(full_msg[:n_chars], F_SYS_MED, (240, 252, 255, 255))],
            accent=(0, 215, 255), badge="★ HOST SELECTED ★", progress=1.0, t=global_t
        )

    elif kind == "s3_sys_msg2":
        zoom = 1.25 + 0.1 * ep
        shk = 7.0 * math.exp(-local_t * 5.0)
        im = crop_cam(RAW_WAKE, 665, 380, zoom, shake_x=math.sin(global_t * 40) * shk)
        base = grade_np(im, tint=(0.68, 0.92, 1.28), brightness=0.80, contrast=1.28, vig=0.84)
        add_glow_circle(glow_arr, W // 2, 270, 440, (0, 200, 255), 0.45 + 0.12 * math.sin(global_t * 8))
        draw_particles(od, PARTS_MANA, global_t, (80, 235, 255), alpha_mult=0.95, speed=1.6)
        if frame_idx % 9 == 0:
            draw_lightning_bolt(od, 170, 110, 290, 460, (40, 215, 255), width=2, seed=frame_idx)
            draw_lightning_bolt(od, 1110, 120, 990, 470, (40, 215, 255), width=2, seed=frame_idx + 3)
        draw_system_panel(
            od, (200, 110, 1080, 450),
            "[ SPECIAL ABILITY UNLOCKED ]",
            [("INFINITE LEVELING", F_SYS_BIG, (255, 240, 120, 255)),
             ("EXP GAIN: UNLIMITED   •   RANK CAP: NONE", F_SYS_SM, (130, 240, 255, 255))],
            accent=(0, 225, 255), badge="★ MYTHIC SKILL ★", progress=min(1.0, local_t / 0.45), t=global_t
        )

    elif kind == "s3_mc_shock":
        zoom = 2.05 + 0.25 * ep
        im = crop_cam(RAW_WAKE, 658, 356, zoom)
        base = grade_np(im, tint=(0.74, 0.96, 1.28), brightness=0.96, contrast=1.24, vig=0.82)
        e1 = src_to_screen(637, 360, SRC_W, SRC_H, 658, 356, zoom)
        e2 = src_to_screen(675, 349, SRC_W, SRC_H, 658, 356, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (40, 225, 255), intensity=0.55 + 0.25 * math.sin(global_t * 5), scale=0.8, streak=False)
        draw_particles(od, PARTS_MANA, global_t, (80, 235, 255), alpha_mult=0.75, speed=0.9)

    elif kind == "s3_sys_msg3":
        zoom = 1.18 + 0.1 * ep
        im = crop_cam(RAW_WAKE, 668, 395, zoom)
        base = grade_np(im, tint=(0.68, 0.90, 1.24), brightness=0.76, contrast=1.24, vig=0.84)
        add_glow_circle(glow_arr, W // 2, 260, 420, (0, 200, 255), 0.35)
        draw_particles(od, PARTS_MANA, global_t, (50, 220, 255), alpha_mult=0.85, speed=1.2)
        draw_system_panel(
            od, (215, 95, 1065, 495),
            "[ PLAYER STATUS — AWAKENING ]",
            [("Your journey to becoming the strongest begins now.", F_SYS_SM, (235, 250, 255, 255))],
            accent=(0, 215, 255), stat_bars=True, progress=1.0, t=global_t
        )

    # --------------------------------------------------------
    # SCENE 4: THE AWAKENING (ACTION MONTAGE & TRANSFORMATION)
    # --------------------------------------------------------
    elif kind == "s4_narr":
        zoom = 1.05 + 0.18 * ep
        im = crop_cam(RAW_WAKE, 675, 405, zoom)
        base = grade_np(im, tint=(0.75, 0.90, 1.22), brightness=0.84, contrast=1.22, vig=0.82)
        e1 = src_to_screen(637, 360, SRC_W, SRC_H, 675, 405, zoom)
        e2 = src_to_screen(675, 349, SRC_W, SRC_H, 675, 405, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (40, 215, 255), intensity=0.65, scale=0.85, streak=True)
        draw_particles(od, PARTS_MANA, global_t, (55, 220, 255), alpha_mult=0.9, speed=1.6)

    elif kind == "s4_montage":
        phase = shot["extra"]["phase"]
        lvl_from = shot["extra"]["lvl_from"]
        lvl_to = shot["extra"]["lvl_to"]
        cur_lvl = int(lvl_from + (lvl_to - lvl_from) * ease_in_out(p))
        beat_idx = int(local_t / 0.92)
        beat_t = local_t - beat_idx * 0.92
        flash = max(0.0, 1.0 - beat_t * 5.2)

        # Alternate dynamic hero frames for high-energy battle montage!
        src = RAW_DUNGEON if (phase + beat_idx) % 2 == 0 else RAW_WAKE
        cx_b = 670 + math.sin(beat_idx * 2.1) * 35
        cy_b = 355 if src is RAW_WAKE else 345
        zoom = 1.45 + 0.25 * (beat_t / 0.92) + (0.18 * phase)
        shk = 14.0 * flash
        im = crop_cam(src, cx_b, cy_b, zoom, shake_x=math.sin(global_t * 50) * shk, shake_y=math.cos(global_t * 45) * shk)
        base = grade_np(im, tint=(0.64, 0.88, 1.32), brightness=0.82 + 0.35 * flash, contrast=1.34, vig=0.84)

        # Glowing eyes on hero
        if src is RAW_DUNGEON:
            e1 = src_to_screen(648, 307, SRC_W, SRC_H, cx_b, cy_b, zoom)
            e2 = src_to_screen(681, 307, SRC_W, SRC_H, cx_b, cy_b, zoom)
        else:
            e1 = src_to_screen(637, 360, SRC_W, SRC_H, cx_b, cy_b, zoom)
            e2 = src_to_screen(675, 349, SRC_W, SRC_H, cx_b, cy_b, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (40, 225, 255), intensity=1.0, scale=1.05, streak=True)

        # Anime speed lines radiating from center
        rng = random.Random(frame_idx // 2)
        for _ in range(28):
            ang = rng.uniform(0, math.pi * 2)
            r0 = rng.uniform(220, 380)
            r1 = 820
            x0, y0 = W / 2 + math.cos(ang) * r0, H / 2 + math.sin(ang) * r0
            x1, y1 = W / 2 + math.cos(ang) * r1, H / 2 + math.sin(ang) * r1
            od.line([(x0, y0), (x1, y1)], fill=(150, 235, 255, int(90 + 90 * flash)), width=rng.randint(1, 3))

        # Sweeping cyan energy sword slash arc!
        if beat_t < 0.42:
            sa = int(255 * (1.0 - beat_t / 0.42))
            if beat_idx % 2 == 0:
                od.arc([200, 70, 1080, 620], start=200, end=330, fill=(0, 235, 255, sa), width=22)
                od.arc([210, 80, 1070, 610], start=208, end=322, fill=(255, 255, 255, sa), width=8)
            else:
                od.arc([200, 90, 1080, 650], start=20, end=155, fill=(0, 235, 255, sa), width=22)
                od.arc([210, 100, 1070, 640], start=28, end=148, fill=(255, 255, 255, sa), width=8)

        # Crackling lightning bolts
        if beat_t < 0.28 or phase >= 3:
            draw_lightning_bolt(od, rng.randint(100, 420), 0, rng.randint(480, 700), rng.randint(360, 620), (40, 220, 255), width=3, seed=frame_idx)
            draw_lightning_bolt(od, rng.randint(860, 1180), 0, rng.randint(580, 820), rng.randint(360, 620), (80, 235, 255), width=3, seed=frame_idx + 17)

        draw_particles(od, PARTS_MANA, global_t * 2.2, (80, 240, 255), alpha_mult=1.0, speed=2.6)

        # Floating +XP popup
        xp_val = 250 * phase + beat_idx * 180
        xp_y = int(280 - beat_t * 140)
        xp_a = int(255 * max(0.0, 1.0 - beat_t / 0.85))
        od.text((W // 2 + 160, xp_y), f"+{xp_val:,} XP", font=F_HUD_XP, fill=(255, 240, 110, xp_a))

        # Top-right RPG LEVEL HUD card
        od.rounded_rectangle([W - 320, 56, W - 40, 152], radius=12, fill=(4, 14, 30, 215), outline=(0, 225, 255, 240), width=3)
        od.text((W - 296, 68), f"LVL {cur_lvl:02d}", font=F_HUD_LVL, fill=(255, 245, 130, 255))
        od.text((W - 140, 76), "MONSTER", font=F_SYS_SM, fill=(130, 235, 255, 220))
        od.text((W - 140, 99), "SLAIN", font=F_SYS_SM, fill=(255, 120, 120, 230))
        bar_f = (beat_t / 0.92) % 1.0
        od.rounded_rectangle([W - 296, 120, W - 64, 136], radius=5, fill=(14, 34, 60, 230))
        od.rounded_rectangle([W - 296, 120, W - 296 + int(232 * bar_f), 136], radius=5, fill=(0, 230, 255, 255))

        # Corner badge
        od.rounded_rectangle([40, 56, 300, 102], radius=8, fill=(4, 14, 30, 200), outline=(0, 215, 255, 210), width=2)
        od.text((58, 67), f"DAY {phase * 4 + beat_idx + 1}  •  TRAINING", font=F_SYS_SM, fill=(215, 245, 255, 255))

    elif kind == "s4_charge":
        zoom = 1.65 + 0.55 * ep
        shk = 10.0 * ep
        im = crop_cam(RAW_WAKE, 660, 355, zoom, shake_x=math.sin(global_t * 60) * shk, shake_y=math.cos(global_t * 53) * shk)
        base = grade_np(im, tint=(0.6, 0.88, 1.4), brightness=0.88 + 0.35 * ep, contrast=1.35, vig=0.88)
        e1 = src_to_screen(637, 360, SRC_W, SRC_H, 660, 355, zoom)
        e2 = src_to_screen(675, 349, SRC_W, SRC_H, 660, 355, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (60, 240, 255), intensity=1.2 + 0.4 * ep, scale=1.25, streak=True)
        # Converging shock rings
        rr = int(420 * (1.0 - ep) + 30)
        od.ellipse([W // 2 - rr, H // 2 - rr, W // 2 + rr, H // 2 + rr], outline=(0, 230, 255, 200), width=6)
        od.rounded_rectangle([W - 320, 56, W - 40, 134], radius=12, fill=(4, 14, 30, 225), outline=(255, 220, 80, 255), width=3)
        od.text((W - 294, 72), "LVL 99  99%", font=F_HUD_LVL, fill=(255, 230, 90, 255))
        draw_lightning_bolt(od, W // 2 - 300, 0, W // 2 - 40, H // 2, (40, 225, 255), width=4, seed=frame_idx)
        draw_lightning_bolt(od, W // 2 + 300, 0, W // 2 + 40, H // 2, (40, 225, 255), width=4, seed=frame_idx + 12)

    elif kind == "s4_transform":
        # EPIC LEVEL 100 TRANSFORMATION!
        zoom = 1.06 + 0.14 * ep
        shk = 20.0 * math.exp(-local_t * 2.5)
        im = crop_cam(RAW_DUNGEON, 672, 345, zoom, shake_x=math.sin(global_t * 50) * shk, shake_y=math.cos(global_t * 47) * shk)
        base = grade_np(im, tint=(0.64, 0.90, 1.38), brightness=1.04, contrast=1.32, vig=0.72)
        # Radiant blue god aura behind MC
        mcx, mcy = src_to_screen(672, 375, SRC_W, SRC_H, 672, 345, zoom)
        add_glow_circle(glow_arr, mcx, mcy, 380, (0, 195, 255), 0.58 + 0.15 * math.sin(global_t * 9))
        e1 = src_to_screen(648, 307, SRC_W, SRC_H, 672, 345, zoom)
        e2 = src_to_screen(681, 307, SRC_W, SRC_H, 672, 345, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (80, 245, 255), intensity=1.15, scale=1.1, streak=True)
        # Expanding concentric shockwave rings
        for k in range(3):
            rp = ((local_t * 0.95 + k * 0.33) % 1.0)
            rr = int(60 + rp * 620)
            ra = int(200 * (1.0 - rp))
            od.ellipse([mcx - rr, mcy - rr, mcx + rr, mcy + rr], outline=(90, 235, 255, ra), width=max(2, int(9 * (1.0 - rp))))
        # Constant jagged lightning bolts
        for bi in range(4):
            ang = bi * (math.pi / 2) + local_t * 0.8
            bx1 = mcx + math.cos(ang) * 480
            by1 = mcy + math.sin(ang) * 320
            draw_lightning_bolt(od, mcx, mcy - 20, bx1, by1, (55, 230, 255), width=3, seed=frame_idx + bi * 5)
        draw_particles(od, PARTS_MANA, global_t * 2.5, (120, 245, 255), alpha_mult=0.95, speed=2.6)
        # LEVEL 100 UNLOCKED holographic banner (high above MC's glowing face!)
        if local_t > 1.1:
            bp = min(1.0, (local_t - 1.1) / 0.45)
            draw_system_panel(
                od, (240, 44, 1040, 212),
                "★  ASCENSION COMPLETE  ★",
                [("LEVEL 100 UNLOCKED", F_SYS_BIG, (255, 242, 120, 255))],
                accent=(0, 230, 255), progress=bp, t=global_t
            )
        # Blinding opening flash
        if local_t < 0.75:
            fl = (1.0 - local_t / 0.75) ** 1.6
            base = np.clip(base.astype(np.float32) + fl * np.array([185, 230, 255]), 0, 255).astype(np.uint8)

    elif kind == "s4_ready":
        zoom = 1.42 + 0.16 * ep
        im = crop_cam(RAW_DUNGEON, 672, 355, zoom)
        base = grade_np(im, tint=(0.68, 0.90, 1.32), brightness=0.92, contrast=1.30, vig=0.84)
        mcx, mcy = src_to_screen(672, 355, SRC_W, SRC_H, 672, 355, zoom)
        add_glow_circle(glow_arr, mcx, mcy, 290, (0, 195, 255), 0.42 + 0.1 * math.sin(global_t * 5))
        e1 = src_to_screen(648, 307, SRC_W, SRC_H, 672, 355, zoom)
        e2 = src_to_screen(681, 307, SRC_W, SRC_H, 672, 355, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (70, 238, 255), intensity=1.15, scale=1.1, streak=True)
        draw_particles(od, PARTS_MANA, global_t, (80, 230, 255), alpha_mult=0.85, speed=1.4)

    # --------------------------------------------------------
    # SCENE 5: THE RETURN
    # --------------------------------------------------------
    elif kind == "s5_return_walk":
        zoom = 1.02 + 0.16 * ep
        im = crop_cam(RAW_COURT, 680, 395, zoom)
        base = grade_np(im, tint=(0.95, 0.88, 1.08), brightness=0.84, contrast=1.22, saturation=0.88, vig=0.76)
        # Aura crackling behind MC in foreground left!
        mcx, mcy = src_to_screen(285, 420, SRC_W, SRC_H, 680, 395, zoom)
        add_glow_circle(glow_arr, mcx, mcy, 260, (0, 195, 255), 0.58 + 0.18 * math.sin(global_t * 7))
        if frame_idx % 4 == 0:
            draw_lightning_bolt(od, mcx - 60, mcy - 150, mcx + 40, mcy + 140, (60, 230, 255), width=2, seed=frame_idx)
        draw_particles(od, PARTS_MANA, global_t, (70, 225, 255), alpha_mult=0.85, speed=1.5)

    elif kind == "s5_p1_shock":
        shk = 4.5
        zoom = 1.95 + 0.25 * ep
        im = crop_cam(RAW_COURT, 610, 325, zoom, shake_x=math.sin(global_t * 36) * shk, shake_y=math.cos(global_t * 31) * shk * 0.6)
        base = grade_np(im, tint=(0.74, 0.84, 1.15), brightness=0.82, contrast=1.30, saturation=0.52, vig=0.88)
        # Shock lines
        for ang_deg in range(0, 360, 20):
            ra = math.radians(ang_deg)
            od.line([(W / 2 + math.cos(ra) * 320, H / 2 + math.sin(ra) * 200),
                     (W / 2 + math.cos(ra) * 760, H / 2 + math.sin(ra) * 480)],
                    fill=(190, 225, 255, 65), width=2)

    elif kind == "s5_leader_shock":
        shk = 6.0
        zoom = 2.0 + 0.25 * ep
        im = crop_cam(RAW_COURT, 835, 275, zoom, shake_x=math.sin(global_t * 42) * shk, shake_y=math.cos(global_t * 35) * shk * 0.5)
        base = grade_np(im, tint=(0.70, 0.84, 1.24), brightness=0.78, contrast=1.35, saturation=0.45, vig=0.90)
        # Blue terror reflection from MC's aura on left edge
        add_glow_circle(glow_arr, 80, H // 2, 340, (0, 195, 255), 0.42 + 0.1 * math.sin(global_t * 8))

    elif kind == "s5_mc_cold":
        zoom = 2.1 + 0.26 * ep
        im = crop_cam(RAW_DUNGEON, 668, 320, zoom)
        base = grade_np(im, tint=(0.64, 0.86, 1.32), brightness=0.80, contrast=1.38, saturation=0.78, vig=0.92)
        e1 = src_to_screen(648, 307, SRC_W, SRC_H, 668, 320, zoom)
        e2 = src_to_screen(681, 307, SRC_W, SRC_H, 668, 320, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (55, 238, 255), intensity=1.35, scale=1.18, streak=True)
        draw_particles(od, PARTS_MANA, global_t, (70, 230, 255), alpha_mult=0.75, speed=1.2)

    elif kind == "s5_energy_erupt":
        erupt = ease_out_cubic(min(1.0, max(0.0, (local_t - 0.5) / 2.2)))
        shk = 16.0 * erupt * (0.65 + 0.35 * math.sin(global_t * 48))
        zoom = 1.1 + 0.16 * ep
        im = crop_cam(RAW_DUNGEON, 672, 380, zoom, shake_x=math.sin(global_t * 53) * shk, shake_y=math.cos(global_t * 47) * shk)
        base = grade_np(im, tint=(0.56, 0.88, 1.48), brightness=0.94 + 0.18 * erupt, contrast=1.36, vig=0.78)
        mcx, mcy = src_to_screen(672, 380, SRC_W, SRC_H, 672, 380, zoom)
        add_glow_circle(glow_arr, mcx, mcy, 440, (0, 210, 255), 0.78 * erupt + 0.25)
        e1 = src_to_screen(648, 307, SRC_W, SRC_H, 672, 380, zoom)
        e2 = src_to_screen(681, 307, SRC_W, SRC_H, 672, 380, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (90, 245, 255), intensity=1.45, scale=1.3, streak=True)
        # Smooth feathered rising blue energy pillar behind MC
        sigma = 95.0 + 115.0 * erupt
        col_mask = np.exp(-(((xx - mcx) / sigma) ** 2)).astype(np.float32)
        glow_arr[:, :, 0] += col_mask * (28.0 * erupt)
        glow_arr[:, :, 1] += col_mask * (155.0 * erupt)
        glow_arr[:, :, 2] += col_mask * (235.0 * erupt)
        for bi in range(4):
            draw_lightning_bolt(od, mcx + (bi - 1.5) * 165, 0, mcx + (bi - 1.5) * 65, H, (45, 230, 255), width=3, seed=frame_idx + bi * 7)
        for k in range(3):
            rp = ((local_t * 1.15 + k * 0.33) % 1.0)
            rr = int(80 + rp * 640)
            od.ellipse([mcx - rr, mcy + 60 - int(rr * 0.32), mcx + rr, mcy + 60 + int(rr * 0.32)], outline=(120, 240, 255, int(220 * (1.0 - rp) * erupt)), width=6)
        draw_particles(od, PARTS_MANA, global_t * 3.0, (120, 245, 255), alpha_mult=1.0, speed=3.2)

    # --------------------------------------------------------
    # SCENE 6: THE PLOT TWIST
    # --------------------------------------------------------
    elif kind == "s6_glitch":
        danger_sub = True
        zoom = 1.2 + 0.1 * ep
        im = crop_cam(RAW_DUNGEON, 672, 365, zoom)
        # Crossfade violently from blue to blood-red
        r_f = ease_in_out(p)
        base = grade_np(im,
                        tint=(0.6 + 0.9 * r_f, 0.88 - 0.55 * r_f, 1.35 - 0.95 * r_f),
                        brightness=0.78, contrast=1.42, vig=0.9)
        base = apply_chromatic_glitch(base, strength=1.1 * (0.4 + 0.6 * math.sin(local_t * 16) ** 2), seed=frame_idx)
        strobe = 0.5 + 0.5 * math.sin(global_t * 18)
        add_glow_circle(glow_arr, W // 2, H // 2, 460, (255, 25, 35), 0.38 * strobe * r_f)

    elif kind == "s6_red_warning":
        danger_sub = True
        zoom = 1.12 + 0.08 * ep
        shk = 6.0 * abs(math.sin(global_t * 28))
        im = crop_cam(RAW_DUNGEON, 672, 365, zoom, shake_x=math.sin(global_t * 45) * shk)
        base = grade_np(im, tint=(1.32, 0.38, 0.42), brightness=0.66, contrast=1.40, vig=0.92)
        strobe = 0.5 + 0.5 * math.sin(global_t * 12.0)
        add_glow_circle(glow_arr, W // 2, 270, 480, (255, 30, 30), 0.28 + 0.24 * strobe)
        draw_particles(od, PARTS_ASH, global_t * 1.4, (255, 65, 60), alpha_mult=0.85, speed=1.4)
        draw_system_panel(
            od, (190, 105, 1090, 455),
            "▲  CRITICAL SYSTEM ALERT  ▲",
            [("WARNING!", F_SYS_BIG, (255, 75, 75, 255)),
             ("UNKNOWN ENTITY DETECTED", F_SYS_MED, (255, 228, 228, 255)),
             ("POWER LEVEL:  [ ERROR — BEYOND MEASURE ]", F_SYS_SM, (255, 130, 120, 255))],
            accent=(255, 42, 48), danger=True, progress=min(1.0, local_t / 0.38), t=global_t
        )
        # Red flashing screen edge border
        od.rectangle([0, 0, W - 1, H - 1], outline=(255, 30, 30, int(190 * strobe)), width=14)

    elif kind == "s6_mc_panic":
        danger_sub = True
        zoom = 2.05 + 0.25 * ep
        shk = 7.0 * math.exp(-local_t * 3.0)
        im = crop_cam(RAW_DUNGEON, 668, 320, zoom, shake_x=math.sin(global_t * 48) * shk)
        base = grade_np(im, tint=(1.35, 0.52, 0.54), brightness=0.82, contrast=1.36, vig=0.9)
        e1 = src_to_screen(648, 307, SRC_W, SRC_H, 668, 320, zoom)
        e2 = src_to_screen(681, 307, SRC_W, SRC_H, 668, 320, zoom)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (120, 225, 255), intensity=0.55, scale=0.9, streak=False)
        draw_particles(od, PARTS_ASH, global_t, (255, 75, 65), alpha_mult=0.75, speed=1.3)

    elif kind == "s6_twist_narr":
        danger_sub = True
        # Dramatic vertical tilt reveal up the jagged spire toward the hooded villain!
        cy = 540 - 240 * ep
        zoom = 1.24 - 0.14 * ep
        im = crop_cam(RAW_VILLAIN, 670, cy, zoom)
        base = grade_np(im, tint=(1.12, 0.85, 0.88), brightness=0.86, contrast=1.22, vig=0.82)
        fl = 0.25 if frame_idx % 28 in (0, 1) else 0.0
        if fl > 0:
            base = np.clip(base.astype(np.float32) + fl * np.array([150, 40, 40]), 0, 255).astype(np.uint8)
        e1 = src_to_screen(654, 152, SRC_W, SRC_H, 670, cy, zoom)
        e2 = src_to_screen(685, 148, SRC_W, SRC_H, 670, cy, zoom)
        if e1[1] > -20:
            draw_glow_eye_pair(od, glow_arr, e1, e2, (255, 30, 40), intensity=0.95, scale=0.9, streak=True)
        draw_particles(od, PARTS_ASH, global_t, (255, 75, 50), alpha_mult=0.85, speed=1.1)

    elif kind == "s6_villain_reveal":
        danger_sub = True
        zoom = 1.08 + 0.52 * ep
        cy = 290 - 115 * ep
        shk = 4.0 * math.exp(-local_t * 2.0)
        im = crop_cam(RAW_VILLAIN, 670, cy, zoom, shake_x=math.sin(global_t * 38) * shk)
        base = grade_np(im, tint=(1.18, 0.78, 0.82), brightness=0.90, contrast=1.28, vig=0.86)
        e1 = src_to_screen(654, 152, SRC_W, SRC_H, 670, cy, zoom)
        e2 = src_to_screen(685, 148, SRC_W, SRC_H, 670, cy, zoom)
        pulse = 1.05 + 0.35 * math.sin(global_t * 6.0)
        draw_glow_eye_pair(od, glow_arr, e1, e2, (255, 25, 38), intensity=pulse, scale=1.2 + 0.3 * ep, streak=True)
        if frame_idx % 16 in (0, 1):
            draw_lightning_bolt(od, 940, 0, 740, 460, (255, 45, 55), width=3, seed=frame_idx)
        draw_particles(od, PARTS_ASH, global_t, (255, 65, 50), alpha_mult=0.95, speed=1.35)

    elif kind == "s6_tbc":
        show_bars = False
        base = np.full((H, W, 3), (6, 4, 8), dtype=np.uint8)
        # subtle crimson villain background echo
        if local_t < 1.2:
            echo = grade_np(crop_cam(RAW_VILLAIN, 670, 165, 2.2), tint=(1.4, 0.3, 0.3), brightness=0.35 * (1.0 - local_t / 1.2), contrast=1.3)
            base = np.clip(base.astype(np.float32) + echo, 0, 255).astype(np.uint8)
        ta = ease_out_cubic(min(1.0, local_t / 0.7))
        add_glow_circle(glow_arr, W // 2, H // 2, 340, (255, 30, 40), 0.32 * ta)
        txt = "TO BE CONTINUED..."
        tw = od.textbbox((0, 0), txt, font=F_CHAP_TTL)[2]
        od.text(((W - tw) // 2 + 4, H // 2 - 36 + 4), txt, font=F_CHAP_TTL, fill=(0, 0, 0, int(240 * ta)))
        od.text(((W - tw) // 2, H // 2 - 36), txt, font=F_CHAP_TTL, fill=(255, 72, 78, int(255 * ta)))
        od.line([(W // 2 - 220, H // 2 + 42), (W // 2 + 220, H // 2 + 42)], fill=(255, 60, 68, int(200 * ta)), width=3)

    # --------------------------------------------------------
    # END SCREEN
    # --------------------------------------------------------
    elif kind == "end_card":
        show_bars = False
        # Split Electric Blue (MC left) vs Crimson Red (Villain right)
        left_im = grade_np(crop_cam(RAW_DUNGEON, 670, 345, 1.35 + 0.08 * ep), tint=(0.45, 0.78, 1.35), brightness=0.45, contrast=1.25, vig=0.7)
        right_im = grade_np(crop_cam(RAW_VILLAIN, 670, 220, 1.35 + 0.08 * ep), tint=(1.35, 0.36, 0.42), brightness=0.45, contrast=1.28, vig=0.7)
        # Diagonal glowing split mask
        mask = (xx + (yy - H * 0.5) * 0.25) < (W * 0.5)
        base = np.where(mask[..., None], left_im, right_im)
        # Lightning crack right along the split line
        if frame_idx % 3 != 0:
            draw_lightning_bolt(od, W // 2 - 90, 0, W // 2 + 90, H, (255, 255, 255), width=3, jitter=18, seed=frame_idx)
        add_glow_circle(glow_arr, W // 2, H // 2, 340, (120, 150, 255), 0.22)
        draw_particles(od, PARTS_MANA, global_t, (60, 215, 255), alpha_mult=0.7, speed=1.2)
        draw_particles(od, PARTS_ASH, global_t * 0.9, (255, 65, 60), alpha_mult=0.7, speed=1.2)

        ta = ease_out_cubic(min(1.0, local_t / 0.6))
        # Dark center translucent backdrop card for crisp readability
        od.rounded_rectangle([210, 155, 1070, 565], radius=24, fill=(6, 8, 16, int(195 * ta)), outline=(255, 255, 255, int(110 * ta)), width=3)

        p2_txt = "PART 2?"
        pw = od.textbbox((0, 0), p2_txt, font=F_END_BIG)[2]
        tx = (W - (pw + 90)) // 2
        od.text((tx + 4, 214 + 4), p2_txt, font=F_END_BIG, fill=(0, 0, 0, int(240 * ta)))
        od.text((tx, 214), p2_txt, font=F_END_BIG, fill=(255, 240, 130, int(255 * ta)))
        # Animated custom glowing flame icon!
        draw_vector_flame(od, tx + pw + 56, 260, scale=1.05 + 0.08 * math.sin(global_t * 7), t=global_t)

        # CTA tagline
        cta = "Subscribe for more Roblox Manhwa stories!"
        cw = od.textbbox((0, 0), cta, font=F_END_SUB)[2]
        od.text(((W - cw) // 2 + 2, 340 + 2), cta, font=F_END_SUB, fill=(0, 0, 0, int(230 * ta)))
        od.text(((W - cw) // 2, 340), cta, font=F_END_SUB, fill=(235, 245, 255, int(255 * ta)))

        # Animated pulsing SUBSCRIBE button
        pulse_s = 1.0 + 0.04 * math.sin(global_t * 6.5)
        bw, bh = int(310 * pulse_s), int(70 * pulse_s)
        bx0, by0 = (W - bw) // 2, 435 - (bh - 70) // 2
        od.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=35, fill=(230, 28, 38, int(255 * ta)), outline=(255, 255, 255, int(220 * ta)), width=3)
        st = "SUBSCRIBE"
        sw = od.textbbox((0, 0), st, font=F_END_BTN)[2]
        od.text(((W - sw) // 2, by0 + (bh - 36) // 2), st, font=F_END_BTN, fill=(255, 255, 255, int(255 * ta)))

        # Fade out very end
        if local_t > dur - 1.2:
            fo = max(0.0, (dur - local_t) / 1.2)
            base = (base.astype(np.float32) * fo).astype(np.uint8)
            od.rectangle([0, 0, W, H], fill=(0, 0, 0, int(255 * (1.0 - fo))))

    else:
        base = np.zeros((H, W, 3), dtype=np.uint8)

    # Letterbox bars
    if show_bars:
        draw_letterbox(od, height=34, alpha=215)

    # Subtitles synced cleanly to voice_start
    if shot.get("caption_text") and shot.get("voice_start") is not None:
        vt = global_t - shot["voice_start"]
        if vt >= -0.15:
            sa = ease_out_cubic(min(1.0, (vt + 0.15) / 0.25))
            # Keep visible until 0.3s before shot end
            rem = shot["end"] - global_t
            if rem < 0.35:
                sa *= max(0.0, rem / 0.35)
            draw_subtitle(od, shot.get("caption_role"), shot["caption_text"], alpha=sa, danger_sys=danger_sub)

    # Composite additive glow (already in 0..255 scale!) + RGBA overlay
    comp = np.clip(base.astype(np.float32) + glow_arr, 0, 255).astype(np.uint8)
    out_img = Image.fromarray(comp, mode="RGB").convert("RGBA")
    out_img = Image.alpha_composite(out_img, overlay)
    return out_img.convert("RGB")


def main():
    import sys
    preview_only = "--preview-only" in sys.argv
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    shots = manifest["shots"]
    total_dur = manifest["total_duration"]
    total_frames = int(round(total_dur * FPS))

    preview_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/b9b92584-f1fa-4d98-a6ba-1bec2a1a0a9c/scratch/previews"
    os.makedirs(preview_dir, exist_ok=True)
    capture_ids = {
        "title_card": 0.55,
        "s1_walk": 0.45,
        "s1_p1_mock": 0.5,
        "s2_gate_slam": 0.28,
        "s3_sys_msg2": 0.55,
        "s4_montage_2": 0.35,
        "s4_transform": 0.55,
        "s5_energy_erupt": 0.65,
        "s6_red_warning": 0.55,
        "s6_villain_reveal": 0.55,
        "end_card": 0.5,
    }

    if preview_only:
        for s in shots:
            if s["id"] in capture_ids:
                lt = s["dur"] * capture_ids[s["id"]]
                gt = s["start"] + lt
                img = render_frame(s, lt, gt)
                out_p = os.path.join(preview_dir, f"{s['id']}.jpg")
                img.save(out_p, quality=90)
                print(f"Saved preview: {out_p}")
        return

    print(f"Rendering {total_frames} frames ({total_dur:.2f}s @ {FPS}fps, {W}x{H}) -> {OUT_VIDEO}")

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", AUDIO_PATH,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        OUT_VIDEO,
    ]
    ff_log_path = "/tmp/ffmpeg_render.log"
    ff_log = open(ff_log_path, "wb")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log)
    captured = set()

    t0 = time.time()
    shot_idx = 0
    for fi in range(total_frames):
        gt = fi / FPS
        while shot_idx < len(shots) - 1 and gt >= shots[shot_idx]["end"]:
            shot_idx += 1
        shot = shots[shot_idx]
        lt = max(0.0, gt - shot["start"])

        frame_img = render_frame(shot, lt, gt)
        proc.stdin.write(frame_img.tobytes())

        sid = shot["id"]
        if sid in capture_ids and sid not in captured and (lt / max(0.01, shot["dur"])) >= capture_ids[sid]:
            frame_img.save(os.path.join(preview_dir, f"{sid}.jpg"), quality=88)
            captured.add(sid)

        if fi % (FPS * 15) == 0 or fi == total_frames - 1:
            elapsed = time.time() - t0
            pct = (fi + 1) / total_frames * 100.0
            fps_r = (fi + 1) / max(0.01, elapsed)
            print(f"  [{pct:5.1f}%] frame {fi+1}/{total_frames} ({gt:5.1f}s/{total_dur:.1f}s) | {shot['id']:18s} | {fps_r:.1f} fps", flush=True)

    proc.stdin.close()
    ret = proc.wait()
    ff_log.close()
    if ret != 0:
        with open(ff_log_path, "r", errors="ignore") as f:
            print("FFMPEG ERROR:\n", f.read()[-2000:])
        raise SystemExit(ret)

    sz_mb = os.path.getsize(OUT_VIDEO) / (1024 * 1024)
    print(f"\nDONE! Rendered {OUT_VIDEO} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
