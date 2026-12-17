"""Class-conditioned DDPM in torch for 8x8 single-channel shape images ("circle" vs "square")."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 8
CLASSES = ("circle", "square")
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASSES)}
TIMESTEPS = 20


def cosine_schedule(timesteps=TIMESTEPS, s=0.008):
    """Cosine noise schedule returning (betas, alphas, alpha_bars)."""
    steps = timesteps + 1
    positions = torch.linspace(0, timesteps, steps, dtype=torch.float32)
    alpha_bars = torch.cos(((positions / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bars = alpha_bars / alpha_bars[0]
    betas = torch.clamp(1 - alpha_bars[1:] / alpha_bars[:-1], min=1e-5, max=0.999)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars


def make_shape_batch(labels, seed=0, size=IMAGE_SIZE, jitter=0.4):
    """Generate jittered 8x8 shape images in [-1, 1] and their class labels."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.as_tensor(labels, dtype=torch.long)
    count = labels.shape[0]
    coords = torch.arange(size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    cx = (size - 1) / 2.0 + (torch.rand(count, generator=generator) * 2 - 1) * jitter
    cy = (size - 1) / 2.0 + (torch.rand(count, generator=generator) * 2 - 1) * jitter
    scale = 0.95 + torch.rand(count, generator=generator) * 0.10
    dx = xx.unsqueeze(0) - cx.view(count, 1, 1)
    dy = yy.unsqueeze(0) - cy.view(count, 1, 1)
    circle_r = (2.7 * scale).view(count, 1, 1)
    square_half = (2.5 * scale).view(count, 1, 1)
    circle = dx * dx + dy * dy <= circle_r ** 2
    square = torch.maximum(dx.abs(), dy.abs()) <= square_half
    mask = torch.where((labels == 0).view(count, 1, 1), circle, square)
    images = (mask.float() * 2.0 - 1.0).reshape(count, size * size)
    return images, labels


class Denoiser(nn.Module):
    """Small MLP denoiser conditioned on sinusoidal time embedding and a learned class embedding."""

    def __init__(self, num_classes=len(CLASSES), hidden=128, time_dim=16):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, hidden), nn.SiLU())
        self.class_embedding = nn.Embedding(num_classes, hidden)
        self.input_proj = nn.Linear(IMAGE_SIZE * IMAGE_SIZE, hidden)
        self.middle = nn.Linear(hidden, hidden)
        self.output = nn.Linear(hidden, IMAGE_SIZE * IMAGE_SIZE)

    def time_embedding(self, t):
        half = self.time_dim // 2
        frequencies = torch.exp(
            torch.arange(half, dtype=torch.float32) * (-math.log(10000.0) / max(half - 1, 1))
        )
        angles = t.float().unsqueeze(1) * frequencies.unsqueeze(0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    def forward(self, x, t, y):
        condition = self.time_mlp(self.time_embedding(t)) + self.class_embedding(y)
        hidden = F.silu(self.input_proj(x) + condition)
        hidden = F.silu(self.middle(hidden) + condition)
        return self.output(hidden)


class DDPM:
    """Class-conditioned denoising diffusion model on 8x8 images."""

    def __init__(self, timesteps=TIMESTEPS, hidden=128, seed=0):
        torch.manual_seed(seed)
        self.timesteps = timesteps
        self.betas, self.alphas, self.alpha_bars = cosine_schedule(timesteps)
        self.model = Denoiser(hidden=hidden)
        self.losses = []
        self.trained = False

    def train(self, steps=2500, batch_size=64, lr=3e-3, seed=0, num_per_class=128):
        """Fit the denoiser with MSE noise prediction on synthetic jittered shapes."""
        labels = torch.arange(len(CLASSES)).repeat_interleave(num_per_class)
        images, labels = make_shape_batch(labels, seed=seed + 1)
        generator = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        self.losses = []
        for _ in range(steps):
            index = torch.randint(0, images.shape[0], (batch_size,), generator=generator)
            x0 = images[index]
            y = labels[index]
            t = torch.randint(0, self.timesteps, (batch_size,), generator=generator)
            noise = torch.randn(x0.shape, generator=generator)
            alpha_bar = self.alpha_bars[t].unsqueeze(1)
            x_t = alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise
            predicted = self.model(x_t, t, y)
            loss = F.mse_loss(predicted, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.losses.append(loss.item())
        self.model.eval()
        self.trained = True
        return self

    @torch.no_grad()
    def sample(self, class_name, seed=0):
        """Sample an 8x8 grid in [0, 1] for the given class from seeded Gaussian noise."""
        if class_name not in CLASS_TO_IDX:
            raise ValueError(f"unknown class: {class_name!r}")
        self.model.eval()
        generator = torch.Generator().manual_seed(seed)
        label = torch.tensor([CLASS_TO_IDX[class_name]], dtype=torch.long)
        x = torch.randn(1, IMAGE_SIZE * IMAGE_SIZE, generator=generator)
        for t in reversed(range(self.timesteps)):
            step = torch.tensor([t], dtype=torch.long)
            eps = self.model(x, step, label)
            alpha_t = self.alphas[t]
            alpha_bar_t = self.alpha_bars[t]
            beta_t = self.betas[t]
            alpha_bar_prev = self.alpha_bars[t - 1] if t > 0 else torch.tensor(1.0)
            x0 = ((x - (1.0 - alpha_bar_t).sqrt() * eps) / alpha_bar_t.sqrt()).clamp(-1.0, 1.0)
            mean = (
                alpha_bar_prev.sqrt() * beta_t / (1.0 - alpha_bar_t) * x0
                + alpha_t.sqrt() * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t) * x
            )
            if t > 0:
                variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
                x = mean + variance.sqrt() * torch.randn(x.shape, generator=generator)
            else:
                x = mean
        return ((x.reshape(IMAGE_SIZE, IMAGE_SIZE) + 1.0) / 2.0).clamp(0.0, 1.0)


def to_ppm_bytes(grid):
    """Serialize an HxW single-channel grid in [0, 1] (tensor or nested list) to binary PPM (P6)."""
    tensor = torch.as_tensor(grid, dtype=torch.float32)
    if tensor.dim() != 2:
        raise ValueError("grid must be 2D")
    height, width = tensor.shape
    values = (tensor.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    rgb = values.unsqueeze(-1).expand(height, width, 3).reshape(-1).tolist()
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + bytes(rgb)


def save_ppm(grid, path):
    with open(path, "wb") as file:
        file.write(to_ppm_bytes(grid))


def train_ddpm(steps=2500, seed=0):
    """Convenience: return a trained DDPM."""
    return DDPM(seed=seed).train(steps=steps, seed=seed)
