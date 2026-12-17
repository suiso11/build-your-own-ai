"""Tiny trained vision-language model in torch for synthetic shape/color visual question answering."""

import math
import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

SHAPES = ("circle", "square")
COLORS = {
    "red": (230, 50, 50),
    "green": (50, 200, 90),
    "blue": (60, 120, 235),
    "yellow": (240, 210, 60),
}
SHAPE_ANSWERS = list(SHAPES)
COLOR_ANSWERS = list(COLORS)
ANSWERS = SHAPE_ANSWERS + COLOR_ANSWERS
ANSWER_TO_IDX = {answer: index for index, answer in enumerate(ANSWERS)}
IMAGE_SIZE = 16
PATCH_SIZE = 4

QUESTION_TEMPLATES = {
    "shape": (
        "What shape is in the image?",
        "What shape is this?",
        "Is it a circle or a square?",
        "Which shape do you see?",
    ),
    "color": (
        "What color is the object?",
        "What color is shown?",
        "Which colour is the object?",
        "What colour do you see?",
    ),
}


def _build_vocab():
    words = set(ANSWERS)
    for templates in QUESTION_TEMPLATES.values():
        for question in templates:
            words.update(re.findall(r"[a-z]+", question.lower()))
    return ["<unk>"] + sorted(words)


VOCAB = _build_vocab()
TOKEN_TO_IDX = {word: index for index, word in enumerate(VOCAB)}


def question_type(question):
    """Classify a template question as asking about 'shape' or 'color'."""
    tokens = set(re.findall(r"[a-z]+", question.lower()))
    if tokens & {"color", "colour"}:
        return "color"
    if tokens & {"shape", "circle", "square"}:
        return "shape"
    raise ValueError(f"unsupported question: {question!r}")


def tokenize(question):
    ids = [TOKEN_TO_IDX.get(word, 0) for word in re.findall(r"[a-z]+", question.lower())]
    return ids or [0]


def make_shape_image(shape, color, size=IMAGE_SIZE, offset=(0, 0), scale=1.0, noise=0.0, seed=0):
    """Render an HxWx3 grid (RGB tuples 0..255) of a filled shape on black."""
    if shape not in SHAPES:
        raise ValueError(f"unknown shape: {shape!r}")
    if isinstance(color, str):
        if color not in COLORS:
            raise ValueError(f"unknown color: {color!r}")
        rgb = COLORS[color]
    else:
        rgb = tuple(color)
    rng = random.Random(seed)
    cx = (size - 1) / 2.0 + offset[0]
    cy = (size - 1) / 2.0 + offset[1]
    grid = []
    for y in range(size):
        row = []
        for x in range(size):
            if shape == "circle":
                inside = (x - cx) ** 2 + (y - cy) ** 2 <= (size * 0.3 * scale) ** 2
            else:
                inside = max(abs(x - cx), abs(y - cy)) <= size * 0.28 * scale
            base = rgb if inside else (0, 0, 0)
            if noise > 0.0:
                base = tuple(max(0, min(255, round(v + rng.gauss(0.0, noise * 255.0)))) for v in base)
            row.append(base)
        grid.append(row)
    return grid


def patchify(image, patch_size=PATCH_SIZE):
    """Split an image (HxWx3 grid or CxHxW tensor) or batch (B,C,H,W) into patch vectors."""
    if isinstance(image, torch.Tensor):
        tensor = image.float()
        if tensor.dim() == 3:
            if tensor.shape[-1] == 3 and tensor.shape[0] != 3:
                tensor = tensor.permute(2, 0, 1)
            tensor = tensor.unsqueeze(0)
            batched = False
        elif tensor.dim() == 4:
            batched = True
        else:
            raise ValueError("image tensor must be 3D or 4D")
    else:
        tensor = torch.as_tensor(image, dtype=torch.float32) / 255.0
        if tensor.dim() != 3 or tensor.shape[-1] != 3:
            raise ValueError("image grid must be HxWx3")
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        batched = False
    batch, channels, height, width = tensor.shape
    if channels != 3:
        raise ValueError("expected 3 color channels")
    if patch_size <= 0 or height % patch_size or width % patch_size:
        raise ValueError("image dimensions must be multiples of patch_size")
    patches = tensor.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(batch, -1, channels * patch_size * patch_size)
    return patches if batched else patches[0]


def image_to_batch(image):
    """Convert a single HxWx3 grid or CxHxW tensor into a normalized (1, 3, H, W) tensor."""
    if isinstance(image, torch.Tensor):
        tensor = image.float()
        if tensor.dim() == 3 and tensor.shape[-1] == 3 and tensor.shape[0] != 3:
            tensor = tensor.permute(2, 0, 1)
    else:
        tensor = torch.as_tensor(image, dtype=torch.float32) / 255.0
        if tensor.dim() == 3 and tensor.shape[-1] == 3:
            tensor = tensor.permute(2, 0, 1)
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 4 or tensor.shape[1] != 3:
        raise ValueError("image must be HxWx3 or 3xHxW")
    return tensor


def synthetic_dataset(num_images=480, seed=0, size=IMAGE_SIZE, jitter=1.5, noise=0.04):
    """Generate balanced synthetic shape/color images with jittered position, scale and noise."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(num_images, generator=generator)
    shape_idx = (torch.arange(num_images) % len(SHAPES))[order]
    color_idx = ((torch.arange(num_images) // len(SHAPES)) % len(COLOR_ANSWERS))[order]
    coords = torch.arange(size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    cx = (size - 1) / 2.0 + (torch.rand(num_images, generator=generator) * 2 - 1) * jitter
    cy = (size - 1) / 2.0 + (torch.rand(num_images, generator=generator) * 2 - 1) * jitter
    scale = 0.85 + torch.rand(num_images, generator=generator) * 0.30
    dx = xx.unsqueeze(0) - cx.view(num_images, 1, 1)
    dy = yy.unsqueeze(0) - cy.view(num_images, 1, 1)
    circle_r = (size * 0.30 * scale).view(num_images, 1, 1)
    circle = dx * dx + dy * dy <= circle_r ** 2
    square_half = (size * 0.28 * scale).view(num_images, 1, 1)
    square = torch.maximum(dx.abs(), dy.abs()) <= square_half
    mask = torch.where((shape_idx == 0).view(num_images, 1, 1), circle, square)
    palette = torch.tensor([COLORS[name] for name in COLOR_ANSWERS], dtype=torch.float32) / 255.0
    colors = palette[color_idx]
    images = colors.view(num_images, 3, 1, 1) * mask.unsqueeze(1).float()
    images = (images + torch.randn(images.shape, generator=generator) * noise).clamp(0.0, 1.0)
    return {
        "images": images,
        "shapes": [SHAPES[index] for index in shape_idx.tolist()],
        "colors": [COLOR_ANSWERS[index] for index in color_idx.tolist()],
    }


class TransformerBlock(nn.Module):
    """Pre-norm transformer encoder block with multi-head self-attention and an MLP."""

    def __init__(self, d_model, n_heads=2, mlp_ratio=2):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * mlp_ratio)
        self.fc2 = nn.Linear(d_model * mlp_ratio, d_model)

    def forward(self, tokens):
        batch, count, dim = tokens.shape
        hidden = self.norm1(tokens)
        qkv = self.qkv(hidden).view(batch, count, 3, self.n_heads, dim // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        context = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, count, dim)
        tokens = tokens + self.proj(context)
        hidden = self.norm2(tokens)
        tokens = tokens + self.fc2(F.gelu(self.fc1(hidden)))
        return tokens


class VisionEncoder(nn.Module):
    """Patchify -> linear patch encoder + positional embeddings -> transformer -> vision embedding."""

    def __init__(self, image_size=IMAGE_SIZE, patch_size=PATCH_SIZE, d_model=32, n_heads=2, n_layers=1):
        super().__init__()
        self.patch_size = patch_size
        patch_dim = patch_size * patch_size * 3
        num_patches = (image_size // patch_size) ** 2
        self.patch_projection = nn.Linear(patch_dim, d_model)
        self.positional = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, images):
        tokens = self.patch_projection(patchify(images, self.patch_size)) + self.positional
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens).mean(dim=1)


class QuestionEncoder(nn.Module):
    """Question text -> token embedding average + learnable question-type embedding."""

    def __init__(self, d_model, vocab_size, num_types=2):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.type_embedding = nn.Embedding(num_types, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, questions):
        token_lists = [tokenize(question) for question in questions]
        lengths = torch.tensor([len(tokens) for tokens in token_lists], dtype=torch.float32)
        max_length = max(len(tokens) for tokens in token_lists)
        padded = torch.zeros(len(token_lists), max_length, dtype=torch.long)
        mask = torch.zeros(len(token_lists), max_length, dtype=torch.float32)
        for row, tokens in enumerate(token_lists):
            padded[row, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            mask[row, :len(tokens)] = 1.0
        embedded = self.token_embedding(padded)
        pooled = (embedded * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
        type_ids = torch.tensor(
            [0 if question_type(question) == "shape" else 1 for question in questions],
            dtype=torch.long,
        )
        return self.norm(pooled + self.type_embedding(type_ids))


class VLM(nn.Module):
    """Vision-language model: vision encoder + question encoder + fused answer classification head."""

    def __init__(self, image_size=IMAGE_SIZE, patch_size=PATCH_SIZE, d_model=48, n_heads=2, n_layers=1, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = VisionEncoder(image_size, patch_size, d_model, n_heads, n_layers)
        self.question_encoder = QuestionEncoder(d_model, len(VOCAB))
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, len(ANSWERS)),
        )
        self.history = []

    def forward(self, images, questions):
        """images: (B, 3, H, W); questions: list[str]; returns answer logits (B, len(ANSWERS))."""
        if isinstance(questions, str):
            questions = [questions]
        vision = self.encoder(images)
        language = self.question_encoder(questions)
        return self.head(torch.cat([vision, language], dim=-1))

    def fit(self, images, shapes, colors, steps=500, batch_size=32, lr=3e-3, seed=0):
        """Train with cross-entropy on shape/color questions for the given images."""
        if not isinstance(images, torch.Tensor):
            images = torch.as_tensor(images, dtype=torch.float32)
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if len(shapes) != images.shape[0] or len(colors) != images.shape[0]:
            raise ValueError("labels must match number of images")
        shape_targets = torch.tensor([ANSWER_TO_IDX[label] for label in shapes], dtype=torch.long)
        color_targets = torch.tensor([ANSWER_TO_IDX[label] for label in colors], dtype=torch.long)
        generator = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()
        self.history = []
        for _ in range(steps):
            indices = torch.randint(0, images.shape[0], (batch_size,), generator=generator)
            questions = []
            targets = []
            for row, index in enumerate(indices.tolist()):
                kind = "shape" if row % 2 == 0 else "color"
                templates = QUESTION_TEMPLATES[kind]
                choice = int(torch.randint(0, len(templates), (1,), generator=generator).item())
                questions.append(templates[choice])
                targets.append(shape_targets[index].item() if kind == "shape" else color_targets[index].item())
            logits = self.forward(images[indices], questions)
            loss = F.cross_entropy(logits, torch.tensor(targets, dtype=torch.long))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.history.append(loss.item())
        self.eval()
        return self

    @torch.no_grad()
    def answer(self, question, image):
        """Answer a shape or color template question about one image with a single word."""
        kind = question_type(question)
        self.eval()
        logits = self.forward(image_to_batch(image), [question])[0]
        candidates = SHAPE_ANSWERS if kind == "shape" else COLOR_ANSWERS
        indices = [ANSWER_TO_IDX[candidate] for candidate in candidates]
        return ANSWERS[max(indices, key=lambda index: logits[index].item())]


@torch.no_grad()
def evaluate(model, images, shapes, colors):
    """Return held-out VQA accuracy for shape and color questions (argmax over all answers)."""
    model.eval()
    count = len(shapes)
    shape_logits = model(images, [QUESTION_TEMPLATES["shape"][0]] * count)
    color_logits = model(images, [QUESTION_TEMPLATES["color"][0]] * count)
    shape_predictions = shape_logits.argmax(dim=-1).tolist()
    color_predictions = color_logits.argmax(dim=-1).tolist()
    shape_accuracy = sum(ANSWERS[pred] == label for pred, label in zip(shape_predictions, shapes)) / count
    color_accuracy = sum(ANSWERS[pred] == label for pred, label in zip(color_predictions, colors)) / count
    return {"shape": shape_accuracy, "color": color_accuracy}
