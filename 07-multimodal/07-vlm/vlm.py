"""Tiny vision-language model: patchify -> linear projection -> positional embedding -> transformer -> VQA."""

import math
import random
import re

ANSWERS = ["circle", "square", "red", "green", "blue", "yellow"]
SHAPE_ANSWERS = ANSWERS[:2]
COLOR_ANSWERS = ANSWERS[2:]
SHAPES = ("circle", "square")
COLORS = {
    "red": (220, 60, 60),
    "green": (60, 180, 90),
    "blue": (60, 120, 230),
    "yellow": (240, 200, 60),
}


def patchify(image, patch_size=4):
    """Split an HxW RGB grid into row-major flattened patch vectors of length P*P*3."""
    height = len(image)
    width = len(image[0]) if height else 0
    if height == 0 or width == 0 or height % patch_size or width % patch_size:
        raise ValueError("image dimensions must be non-zero multiples of patch_size")
    patches = []
    for py in range(0, height, patch_size):
        for px in range(0, width, patch_size):
            vector = []
            for dy in range(patch_size):
                row = image[py + dy]
                for dx in range(patch_size):
                    vector.extend(row[px + dx])
            patches.append(vector)
    return patches


def make_shape_image(shape, color, size=16, offset=(0, 0), scale=1.0):
    """Render a filled 'circle' or 'square' on a black size x size RGB grid."""
    if shape not in SHAPES:
        raise ValueError(f"unknown shape: {shape!r}")
    grid = [[(0, 0, 0) for _ in range(size)] for _ in range(size)]
    cx = (size - 1) / 2.0 + offset[0]
    cy = (size - 1) / 2.0 + offset[1]
    if shape == "circle":
        radius = size * 0.32 * scale
        for y in range(size):
            for x in range(size):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                    grid[y][x] = color
    else:
        half = size * 0.3 * scale
        for y in range(size):
            for x in range(size):
                if abs(x - cx) <= half and abs(y - cy) <= half:
                    grid[y][x] = color
    return grid


class Linear:
    """Dense layer y = W x + b with fixed random initialization."""

    def __init__(self, in_dim, out_dim, rng):
        bound = 1.0 / math.sqrt(in_dim)
        self.weights = [[rng.uniform(-bound, bound) for _ in range(in_dim)] for _ in range(out_dim)]
        self.bias = [rng.uniform(-0.05, 0.05) for _ in range(out_dim)]

    def __call__(self, x):
        return [sum(w * v for w, v in zip(row, x)) + b for row, b in zip(self.weights, self.bias)]


def _softmax(values):
    peak = max(values)
    exps = [math.exp(v - peak) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def _layer_norm(vector, eps=1e-5):
    mean = sum(vector) / len(vector)
    variance = sum((v - mean) ** 2 for v in vector) / len(vector)
    inverse = 1.0 / math.sqrt(variance + eps)
    return [(v - mean) * inverse for v in vector]


def _unit(vector):
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return list(vector)
    return [v / norm for v in vector]


class VisionEncoder:
    """Fixed-weight ViT-style encoder: patch projection, positional embedding, one transformer block."""

    def __init__(self, size=16, patch_size=4, d_model=8, seed=0):
        if size % patch_size:
            raise ValueError("size must be divisible by patch_size")
        self.size = size
        self.patch_size = patch_size
        self.d_model = d_model
        self.num_patches = (size // patch_size) ** 2
        self.patch_dim = patch_size * patch_size * 3
        self.feature_dim = self.num_patches * d_model
        rng = random.Random(seed)
        self.patch_projection = Linear(self.patch_dim, d_model, rng)
        self.positional = [[rng.uniform(-0.1, 0.1) for _ in range(d_model)] for _ in range(self.num_patches)]
        self.query = Linear(d_model, d_model, rng)
        self.key = Linear(d_model, d_model, rng)
        self.value = Linear(d_model, d_model, rng)
        self.output = Linear(d_model, d_model, rng)
        self.ff1 = Linear(d_model, d_model * 2, rng)
        self.ff2 = Linear(d_model * 2, d_model, rng)

    def encode(self, image):
        """Return the flattened token grid (num_patches * d_model features) for an image."""
        patches = patchify(image, self.patch_size)
        if len(patches) != self.num_patches:
            raise ValueError("image size does not match encoder")
        tokens = []
        for patch, position in zip(patches, self.positional):
            projected = self.patch_projection([value / 255.0 for value in patch])
            tokens.append(_layer_norm([p + e for p, e in zip(projected, position)]))

        queries = [self.query(token) for token in tokens]
        keys = [self.key(token) for token in tokens]
        values = [self.value(token) for token in tokens]
        scale = 1.0 / math.sqrt(self.d_model)
        attended = []
        for i in range(self.num_patches):
            scores = [sum(q * k for q, k in zip(queries[i], keys[j])) * scale for j in range(self.num_patches)]
            weights = _softmax(scores)
            context = [
                sum(weights[j] * values[j][dim] for j in range(self.num_patches))
                for dim in range(self.d_model)
            ]
            mixed = self.output(context)
            attended.append(_layer_norm([tokens[i][dim] + mixed[dim] for dim in range(self.d_model)]))

        output = []
        for token in attended:
            hidden = [max(0.0, value) for value in self.ff1(token)]
            feed = self.ff2(hidden)
            output.append(_layer_norm([token[dim] + feed[dim] for dim in range(self.d_model)]))
        return [value for token in output for value in token]


class VLM:
    """Vision-language model: encoder features + nearest-prototype readout trained on synthetic shapes."""

    def __init__(self, size=16, patch_size=4, d_model=8, seed=0, auto_fit=True):
        self.encoder = VisionEncoder(size, patch_size, d_model, seed)
        self.prototypes = {answer: [] for answer in ANSWERS}
        if auto_fit:
            self.fit()

    def fit(self):
        """Fit readout prototypes on deterministic synthetic shape/color images (tiny training)."""
        self.prototypes = {answer: [] for answer in ANSWERS}
        variants = ((0, 0, 1.0), (-1, 0, 1.0), (1, 0, 0.9), (0, 1, 1.0))
        for shape in SHAPES:
            for color_label, rgb in COLORS.items():
                for dx, dy, scale in variants:
                    image = make_shape_image(shape, rgb, size=self.encoder.size, offset=(dx, dy), scale=scale)
                    feature = _unit(self.encoder.encode(image))
                    self.prototypes[shape].append(feature)
                    self.prototypes[color_label].append(feature)
        return self

    def forward(self, image):
        """Return one cosine-similarity logit per answer in ANSWERS."""
        feature = _unit(self.encoder.encode(image))
        logits = []
        for answer in ANSWERS:
            best = max(sum(a * b for a, b in zip(feature, proto)) for proto in self.prototypes[answer])
            logits.append(best)
        return logits

    def answer(self, question, image):
        """Answer a color or shape question about the image with a single word."""
        kind = question_type(question)
        logits = self.forward(image)
        candidates = SHAPE_ANSWERS if kind == "shape" else COLOR_ANSWERS
        indices = [ANSWERS.index(candidate) for candidate in candidates]
        return ANSWERS[max(indices, key=lambda index: logits[index])]


def question_type(question):
    """Classify a template question as asking about 'shape' or 'color'."""
    tokens = set(re.findall(r"[a-z]+", question.lower()))
    if tokens & {"color", "colour"}:
        return "color"
    if tokens & {"shape", "circle", "square"}:
        return "shape"
    raise ValueError(f"unsupported question: {question!r}")
