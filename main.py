import math
import numpy as np
import imageio
from PIL import Image, ImageDraw, ImageFont

# =====================================================
# CONFIG
# =====================================================

WIDTH = 800
HEIGHT = 800
FPS = 60
DURATION = 15
OUTPUT_FILE = "particle_ring.mp4"

CX, CY = WIDTH // 2, HEIGHT // 2

RING_RADIUS = 250
BALL_RADIUS = 8
RING_THICKNESS = 10

GAP_ANGLE = math.radians(60)
HALF_GAP = GAP_ANGLE / 2

GRAVITY = 1
ROT_SPEED = 0.01

COLLISION_RADIUS = RING_RADIUS - BALL_RADIUS
COLLISION_RADIUS_SQ = COLLISION_RADIUS ** 2

TWO_PI = 2 * math.pi
TOTAL_FRAMES = FPS * DURATION

# =====================================================
# PALETTE
# =====================================================

def make_palette(n=128):
    import colorsys
    pal = np.zeros((n, 3), dtype=np.uint8)
    for i in range(n):
        h = i / n
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
        pal[i] = (int(r*255), int(g*255), int(b*255))
    return pal

PALETTE = make_palette(128)

# =====================================================
# PARTICLES (DYNAMIC ARRAYS)
# =====================================================

capacity = 1024
size = 1

x = np.empty(capacity, np.float32)
y = np.empty(capacity, np.float32)
vx = np.empty(capacity, np.float32)
vy = np.empty(capacity, np.float32)
ci = np.empty(capacity, np.uint8)

x[0] = CX
y[0] = CY
vx[0] = np.random.uniform(-3, 3)
vy[0] = np.random.uniform(-3, 3)
ci[0] = np.random.randint(0, len(PALETTE))

def ensure_capacity(extra):
    global capacity, x, y, vx, vy, ci
    needed = size + extra
    if needed <= capacity:
        return
    while capacity < needed:
        capacity *= 2
    x = np.resize(x, capacity)
    y = np.resize(y, capacity)
    vx = np.resize(vx, capacity)
    vy = np.resize(vy, capacity)
    ci = np.resize(ci, capacity)

# =====================================================
# FRAME BUFFER
# =====================================================

frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

# =====================================================
# TEXT (PIL CACHE)
# =====================================================

font = ImageFont.load_default()
last_text = None
cached_text = None

def render_text(text):
    global last_text, cached_text
    if text == last_text:
        return cached_text

    img = Image.new("RGB", (300, 40), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((10, 10), text, fill=(255, 255, 255), font=font)

    cached_text = np.array(img, dtype=np.uint8)
    last_text = text
    return cached_text

# =====================================================
# RING RENDER (MATCHES PHYSICS)
# =====================================================

YY, XX = np.indices((HEIGHT, WIDTH))

DX = XX - CX
DY = YY - CY

DIST = np.sqrt(DX * DX + DY * DY)
ANGLE = np.arctan2(DY, DX)

BASE_RING = (np.abs(DIST - COLLISION_RADIUS) < RING_THICKNESS * 0.5)

def draw_ring(img, angle):
    rel = (ANGLE - angle + math.pi * 3) % (2 * math.pi) - math.pi
    img[BASE_RING & (np.abs(rel) > HALF_GAP)] = (220, 220, 220)

# =====================================================
# VIDEO WRITER
# =====================================================

writer = imageio.get_writer(
    OUTPUT_FILE,
    fps=FPS,
    codec="libx264",
    ffmpeg_params=["-preset", "ultrafast"]
)

# =====================================================
# MAIN LOOP
# =====================================================

ring_angle = 0.0

print("Rendering... Ctrl+C to stop early")

try:
    for frame_i in range(TOTAL_FRAMES):

        ring_angle += ROT_SPEED

        # ---------------- PHYSICS ----------------

        vy[:size] += GRAVITY
        x[:size] += vx[:size]
        y[:size] += vy[:size]

        dx = x[:size] - CX
        dy = y[:size] - CY

        dist2 = dx * dx + dy * dy

        hit = dist2 >= COLLISION_RADIUS_SQ

        if np.any(hit):

            idx = np.where(hit)[0]

            ang = np.arctan2(dy[idx], dx[idx])

            rel = (ang - ring_angle + math.pi * 3) % TWO_PI - math.pi

            bounce = np.abs(rel) > HALF_GAP
            escape = ~bounce

            # bounce
            b = idx[bounce]
            if b.size:
                d = np.sqrt(dist2[b])
                nx = dx[b] / d
                ny = dy[b] / d

                dot = vx[b] * nx + vy[b] * ny

                vx[b] -= 2 * dot * nx
                vy[b] -= 2 * dot * ny

                x[b] = CX + nx * COLLISION_RADIUS
                y[b] = CY + ny * COLLISION_RADIUS

            # escape -> split
            e = idx[escape]
            if e.size:

                keep = np.ones(size, dtype=bool)
                keep[e] = False

                # compact only ONCE into temporary slices
                x_keep = x[:size][keep]
                y_keep = y[:size][keep]
                vx_keep = vx[:size][keep]
                vy_keep = vy[:size][keep]
                ci_keep = ci[:size][keep]

                new_size = x_keep.shape[0]

                # write back safely
                x[:new_size] = x_keep
                y[:new_size] = y_keep
                vx[:new_size] = vx_keep
                vy[:new_size] = vy_keep
                ci[:new_size] = ci_keep

                size = new_size

                # spawn new particles
                n = len(e) * 2
                ensure_capacity(n)

                x[size:size+n] = CX
                y[size:size+n] = CY
                vx[size:size+n] = np.random.uniform(-3, 3, n)
                vy[size:size+n] = np.random.uniform(-3, 3, n)
                ci[size:size+n] = np.random.randint(0, len(PALETTE), n)

                size += n

                n = len(e) * 2
                ensure_capacity(n)

                x[size:size+n] = CX
                y[size:size+n] = CY
                vx[size:size+n] = np.random.uniform(-3, 3, n)
                vy[size:size+n] = np.random.uniform(-3, 3, n)
                ci[size:size+n] = np.random.randint(0, len(PALETTE), n)

                size += n

        # ---------------- RENDER ----------------

        frame[:] = (15, 15, 25)

        ix = x[:size].astype(np.int32)
        iy = y[:size].astype(np.int32)

        ok = (ix >= 0) & (ix < WIDTH) & (iy >= 0) & (iy < HEIGHT)

        ix = ix[ok]
        iy = iy[ok]

        colors = PALETTE[ci[:size][ok]]

        # 3x3 particle sprite
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                fx = np.clip(ix + ox, 0, WIDTH - 1)
                fy = np.clip(iy + oy, 0, HEIGHT - 1)
                frame[fy, fx] = colors

        draw_ring(frame, ring_angle)

        txt = render_text(f"Balls: {size:,}")
        th, tw = txt.shape[:2]

        x0 = (WIDTH - tw) // 2
        frame[10:10+th, x0:x0+tw] = txt

        writer.append_data(frame)

        if frame_i % 30 == 0:
            print(f"Frame {frame_i}/{TOTAL_FRAMES} | Balls: {size:,}")

except KeyboardInterrupt:
    print("Stopping early... finalizing video")

finally:
    writer.close()
    print("Saved:", OUTPUT_FILE)