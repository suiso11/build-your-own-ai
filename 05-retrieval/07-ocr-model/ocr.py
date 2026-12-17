"""OCR from scratch: 5x7 bitmap digit font, synthetic rendering, segmentation, template matching."""
FONT = {
    "0": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": ("#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": ("..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", "..#..", "..#..", "..#.."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."),
}

GLYPH_H = 7
GLYPH_W = 5
SPACE_W = GLYPH_W
# Max blank columns between adjacent glyphs is spacing(1) + 2 blank side columns = 3.
SPACE_GAP = 4


def _ink(value):
    if isinstance(value, str):
        return value not in ("0", ".", " ")
    return bool(value)


def render_glyph(char, font=FONT):
    """Render one character as a 7-row list of 0/1 lists."""
    rows = font[char]
    return [[1 if ch == "#" else 0 for ch in row] for row in rows]


def render_text(text, font=FONT, spacing=1):
    """Render text into a 7-row grid of 0/1 ints; blank columns separate chars."""
    canvas = [[] for _ in range(GLYPH_H)]
    for char in text:
        if char == " ":
            width = SPACE_W + spacing
            for row in canvas:
                row.extend([0] * width)
            continue
        glyph = render_glyph(char, font)
        for r in range(GLYPH_H):
            canvas[r].extend(glyph[r])
            canvas[r].extend([0] * spacing)
    if not text:
        return [[] for _ in range(GLYPH_H)]
    return canvas


def _bbox(coords):
    rows = [r for r, _ in coords]
    cols = [c for _, c in coords]
    return min(rows), max(rows), min(cols), max(cols)


def trim(bitmap):
    """Return frozenset of (row, col) ink coordinates relative to the ink bounding box."""
    coords = set()
    for r, row in enumerate(bitmap):
        for c, value in enumerate(row):
            if _ink(value):
                coords.add((r, c))
    if not coords:
        return frozenset()
    r0, r1, c0, c1 = _bbox(coords)
    return frozenset((r - r0, c - c0) for r, c in coords)


class Classifier:
    """Nearest-template classifier using Hamming (symmetric difference) distance."""

    def __init__(self, font=FONT):
        self.templates = []
        for char in font:
            self.add_template(char, render_glyph(char, font))

    def add_template(self, label, bitmap):
        self.templates.append((label, trim(bitmap)))

    def predict(self, bitmap):
        target = trim(bitmap)
        if not target or not self.templates:
            return ""
        best_label, best_dist = None, None
        for label, template in self.templates:
            dist = len(target ^ template)
            if best_dist is None or dist < best_dist:
                best_label, best_dist = label, dist
        return best_label


def segment_columns(image):
    """Return list of glyph bounding boxes (r0, r1, c0, c1) and None for blank gaps."""
    rows = len(image)
    width = max((len(row) for row in image), default=0)
    inked = [any(_ink(image[r][c]) for r in range(rows) if c < len(image[r])) for c in range(width)]
    runs = []
    c = 0
    while c < width:
        if not inked[c]:
            c += 1
            continue
        start = c
        while c < width and inked[c]:
            c += 1
        runs.append((start, c - 1))
    segments = []
    prev_end = None
    for start, end in runs:
        if prev_end is not None and start - prev_end - 1 >= SPACE_GAP:
            segments.append(None)
        r0, r1 = rows, -1
        for r in range(rows):
            for cc in range(start, min(end + 1, len(image[r]))):
                if _ink(image[r][cc]):
                    r0 = min(r0, r)
                    r1 = max(r1, r)
        segments.append((r0, r1, start, end))
        prev_end = end
    return segments


class Recognizer:
    """Recognizes digit strings from a binary image grid."""

    def __init__(self, font=FONT, classifier=None):
        self.classifier = classifier or Classifier(font)

    def recognize(self, image):
        """image: rows of 0/1 ints (or '#'.'/'0' chars); returns recognized string."""
        if not image:
            return ""
        out = []
        for segment in segment_columns(image):
            if segment is None:
                if out and out[-1] != " ":
                    out.append(" ")
                continue
            r0, r1, c0, c1 = segment
            bitmap = [image[r][c0:c1 + 1] for r in range(r0, r1 + 1)]
            label = self.classifier.predict(bitmap)
            if label:
                out.append(label)
        return "".join(out).strip()


def make_blank(width=20, height=GLYPH_H):
    return [[0] * width for _ in range(height)]
