"""Prompt-to-image generator: keyword scene spec -> seeded RGB drawing -> PPM (P6)."""

import hashlib
import random
import re

PALETTE = {
    "sky_top": (90, 150, 230),
    "sky_bottom": (190, 220, 245),
    "sun": (250, 210, 60),
    "tree": (60, 150, 70),
    "trunk": (110, 70, 40),
    "circle": (220, 70, 70),
    "square": (240, 130, 50),
    "rect": (240, 130, 50),
    "line": (230, 230, 230),
    "gradient_top": (250, 140, 90),
    "gradient_bottom": (60, 40, 120),
    "night_top": (40, 44, 52),
    "night_bottom": (90, 96, 110),
}
KEYWORDS = ("sky", "sun", "tree", "circle", "square", "rect", "line", "gradient")


def prompt_seed(prompt):
    """Stable 64-bit seed derived from the prompt (unlike built-in hash())."""
    digest = hashlib.sha256(prompt.strip().lower().encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class Image:
    """RGB grid stored as a flat bytearray; supports shape drawing and PPM output."""

    def __init__(self, width, height, background=(0, 0, 0)):
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        self.width = width
        self.height = height
        self.pixels = bytearray(bytes(background) * (width * height))

    def _set(self, x, y, color):
        if 0 <= x < self.width and 0 <= y < self.height:
            offset = (y * self.width + x) * 3
            self.pixels[offset:offset + 3] = bytes(color)

    def get(self, x, y):
        offset = (y * self.width + x) * 3
        return tuple(self.pixels[offset:offset + 3])

    def fill_gradient(self, top, bottom):
        for y in range(self.height):
            t = y / (self.height - 1) if self.height > 1 else 0.0
            color = tuple(round(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
            for x in range(self.width):
                self._set(x, y, color)

    def draw_rect(self, x, y, width, height, color):
        for yy in range(y, y + height):
            for xx in range(x, x + width):
                self._set(xx, yy, color)

    def draw_circle(self, cx, cy, radius, color):
        r2 = radius * radius
        for yy in range(cy - radius, cy + radius + 1):
            for xx in range(cx - radius, cx + radius + 1):
                if (xx - cx) ** 2 + (yy - cy) ** 2 <= r2:
                    self._set(xx, yy, color)

    def draw_line(self, x0, y0, x1, y1, color):
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            self._set(x0, y0, color)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def dominant_color(self):
        counts = {}
        for offset in range(0, len(self.pixels), 3):
            color = tuple(self.pixels[offset:offset + 3])
            counts[color] = counts.get(color, 0) + 1
        return max(counts, key=counts.get)

    def ppm_bytes(self):
        header = f"P6\n{self.width} {self.height}\n255\n".encode("ascii")
        return header + bytes(self.pixels)

    def save_ppm(self, path):
        with open(path, "wb") as file:
            file.write(self.ppm_bytes())


def plan_scene(prompt, width=64, height=48):
    """Turn prompt keywords + prompt-seeded RNG into a deterministic scene spec."""
    tokens = re.findall(r"[a-z]+", prompt.lower())
    rng = random.Random(prompt_seed(prompt))
    if "sky" in tokens:
        background = (PALETTE["sky_top"], PALETTE["sky_bottom"])
    elif "gradient" in tokens:
        background = (PALETTE["gradient_top"], PALETTE["gradient_bottom"])
    else:
        background = (PALETTE["night_top"], PALETTE["night_bottom"])

    shapes = []
    for _ in range(2):
        x0, y0 = rng.randrange(width), rng.randrange(height)
        x1, y1 = rng.randrange(width), rng.randrange(height)
        accent = (rng.randint(110, 200), rng.randint(110, 200), rng.randint(110, 200))
        shapes.append(("line", x0, y0, x1, y1, accent))

    if "sun" in tokens:
        radius = max(2, int(min(width, height) * 0.14))
        cx = int(width * (0.7 + rng.random() * 0.15))
        cy = int(height * (0.18 + rng.random() * 0.1))
        shapes.append(("circle", cx, cy, radius, PALETTE["sun"]))

    if "tree" in tokens:
        base = int(height * 0.8)
        trunk_w = max(2, width // 16)
        trunk_h = max(4, height // 4)
        tx = int(width * (0.35 + rng.random() * 0.3))
        shapes.append(("rect", tx - trunk_w // 2, base - trunk_h, trunk_w, trunk_h, PALETTE["trunk"]))
        canopy_r = max(3, int(min(width, height) * 0.3))
        cx = tx + rng.randint(-width // 20, width // 20)
        shapes.append(("circle", cx, base - trunk_h, canopy_r, PALETTE["tree"]))

    if "circle" in tokens:
        radius = max(2, int(min(width, height) * 0.36))
        cx = width // 2 + rng.randint(-width // 12, width // 12)
        cy = height // 2 + rng.randint(-height // 12, height // 12)
        shapes.append(("circle", cx, cy, radius, PALETTE["circle"]))

    for keyword in ("square", "rect"):
        if keyword in tokens:
            side = max(2, int(min(width, height) * 0.3))
            x = int(width * (0.35 + rng.random() * 0.3))
            y = int(height * (0.35 + rng.random() * 0.3))
            shapes.append(("rect", x, y, side, side, PALETTE[keyword]))

    if "line" in tokens:
        y = int(height * (0.4 + rng.random() * 0.2))
        shapes.append(("line", 0, y, width - 1, y + rng.randint(-height // 8, height // 8), PALETTE["line"]))

    return {
        "prompt": prompt,
        "width": width,
        "height": height,
        "seed": prompt_seed(prompt),
        "keywords": [keyword for keyword in KEYWORDS if keyword in tokens],
        "background": background,
        "shapes": shapes,
    }


def render_scene(scene):
    """Draw a scene spec onto a fresh RGB image."""
    image = Image(scene["width"], scene["height"])
    image.fill_gradient(*scene["background"])
    for shape in scene["shapes"]:
        kind = shape[0]
        if kind == "rect":
            image.draw_rect(*shape[1:])
        elif kind == "circle":
            image.draw_circle(*shape[1:])
        elif kind == "line":
            image.draw_line(*shape[1:])
        elif kind == "gradient":
            image.fill_gradient(*shape[1:])
    return image


def generate(prompt, width=64, height=48):
    """Generate a deterministic RGB image for a text prompt."""
    return render_scene(plan_scene(prompt, width, height))
