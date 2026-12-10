"""
Part b: a diffusion transformer that generates the two-digit images from their captions.

This module follows the Lecture 6 notes, part b. The network is the transformer of "A transformer as the network
of the generator", applied to the pixels: the image is cut into patches of 4 by 4 pixels, which become 98 tokens
with a fixed position embedding from their row and column; your Task 1 of part a cuts and projects them, with
patches of 4 in place of CLIP's 7. The time enters every block through adaLN-Zero, as in
"The time and the class label in every transformer block". The prompt enters every block through a cross-attention
layer between the self-attention and the feed-forward layer, as in "A transformer steered by a prompt", whose keys
and values come from the output vectors of part a's frozen text encoder at every token of the prompt.

The network is trained by flow matching, Lecture 5's straight line x_t = (1 - t) x0 + t eps with the velocity
eps - x0, with the prompt replaced by the empty prompt, the notes' empty condition, for a share of the examples, and it samples with Euler
steps from the noise at time 1 to an image at time 0, with classifier-free guidance ("The strength of the
condition"). Two functions are left for you to write: the cross-attention layer (Task 4) and the guided velocity
(Task 5). The notebook attaches your versions to this module in place of the stubs.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cs687 import clip as clip_module
from cs687.blocks import Attention, FeedForward, autocast
from cs687.data import EMPTY_PROMPT, PAD, TwoDigits, caption_tokens


# ----------------------------------------------------------------------
# Task 4: cross-attention
# ----------------------------------------------------------------------
def cross_attention(
    layer: Attention, X: torch.Tensor, C: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-attention from the vectors of the patches X to the vectors of the prompt C, with several heads.

    The notes' subsection "Attention to the words of a prompt", with the patches in the place of its positions of a
    feature map, as in "A transformer steered by a prompt": Q = X W_q^T, K = C W_k^T, V = C W_v^T, then
    A = softmax(Q K^T / sqrt(d_k)) row by row and H = A V. Use the layer's own matrices layer.q, layer.k and
    layer.v (nn.Linear maps), split the heads with split_heads(..., layer.heads) from cs687.blocks, so that each
    head has d_k = d_model / heads, and compute each head's table of weights. A padding position of C must get the
    weight zero in every row: set its scores to minus infinity before the softmax. Then put the heads side by side
    with merge_heads and apply the output matrix layer.o. Do not add X: the residual connection stays in the block.

    Args:
        layer: an Attention module with the attributes q, k, v, o and heads.
        X: shape (B, N_patch, d_model), the vectors of the patches; they give the queries.
        C: shape (B, N_cond, d_model), the vectors of the prompt; they give the keys and the values.
        mask: shape (B, N_cond), a boolean tensor, True at the real tokens of the prompt and False at its padding.

    Returns:
        The pair (H, A): H of shape (B, N_patch, d_model), the output of the layer after layer.o, and A of shape
        (B, N_patch, N_cond), the table of weights averaged over the heads, each row summing to one.
    """
    raise NotImplementedError("Task 4: implement cross_attention")


# ----------------------------------------------------------------------
# Task 5: the guided velocity
# ----------------------------------------------------------------------
def guided_velocity(
    model: "Generator", x_t: torch.Tensor, t: torch.Tensor, prompt: "Prompt", empty: "Prompt", w: float
) -> torch.Tensor:
    """The velocity of classifier-free guidance at strength w, (1 - w) v(x_t, t, empty) + w v(x_t, t, prompt).

    The notes' subsection "The strength of the condition". Call the network twice on the same noisy images and
    times, once as model(x_t, t, prompt) and once as model(x_t, t, empty), and combine the two velocities.

    Args:
        model: the generator, called as model(x_t, t, prompt).
        x_t: shape (B, 1, H, W), the noisy images.
        t: shape (B,), their times.
        prompt: the vectors of the prompts of the B images.
        empty: the vectors of the empty prompt, for the same B images.
        w: the strength of guidance, a Python float; 1 gives the velocity given the prompt alone.

    Returns:
        The guided velocity, of the shape of x_t.
    """
    raise NotImplementedError("Task 5: implement guided_velocity")


# ----------------------------------------------------------------------
# The prompt as the generator reads it
# ----------------------------------------------------------------------
@dataclass
class Prompt:
    """The vectors of B prompts: the text encoder's output at every token, which tokens are real, and h_eot."""

    states: torch.Tensor   # (B, T, d_text)
    mask: torch.Tensor     # (B, T), True at the real tokens
    eot: torch.Tensor      # (B, d_text)

    def __len__(self) -> int:
        return len(self.states)


class TextBank:
    """The frozen text encoder's vectors of the 100 captions (rows 0 to 99) and of the empty prompt (row 100).

    The encoder never changes, so the vectors of every prompt the generator will read are computed once.
    """

    EMPTY = 100

    def __init__(self, text_encoder: nn.Module):
        device = next(text_encoder.parameters()).device
        tokens = torch.cat([caption_tokens(), torch.tensor([EMPTY_PROMPT])]).to(device)
        with torch.no_grad():
            self.states = text_encoder.states(tokens).float()
            self.eot = text_encoder(tokens).float()
        self.mask = tokens != PAD
        self.tokens = tokens

    def __call__(self, ids: torch.Tensor) -> Prompt:
        """The prompts with the given ids: a pair id a * 10 + b, or TextBank.EMPTY for the empty prompt."""
        return Prompt(self.states[ids], self.mask[ids], self.eot[ids])


# ----------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------
def sinusoid(values: torch.Tensor, width: int) -> torch.Tensor:
    """The sinusoidal vector of Lecture 1 for each value, with its sines in the first half and its cosines in the
    second, shape (..., width)."""
    i = torch.arange(width // 2, device=values.device, dtype=torch.float32)
    angles = values.float()[..., None] * torch.exp(-math.log(10_000.0) * 2 * i / width)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def grid_position(rows: int, cols: int, d: int) -> torch.Tensor:
    """The fixed position embedding of part a's notes: the row's sinusoid in the first half, the column's in the
    second, shape (rows * cols, d), the patches in reading order."""
    r, c = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    return torch.cat([sinusoid(r.reshape(-1), d // 2), sinusoid(c.reshape(-1), d // 2)], dim=-1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class GeneratorBlock(nn.Module):
    """The block of the notes' Figure 12: self-attention and the feed-forward layer with adaLN-Zero for the time,
    and between them Task 4's cross-attention to the vectors of the prompt, x + H."""

    def __init__(self, d: int, heads: int, cross: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(d, heads)
        self.cross = cross
        if cross:
            self.ln_cross = nn.LayerNorm(d, eps=1e-6)
            self.xattn = Attention(d, heads)
            nn.init.zeros_(self.xattn.o.weight)       # the new layer first adds nothing
            nn.init.zeros_(self.xattn.o.bias)
        self.ln2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(d)
        self.ada = nn.Linear(d, 6 * d)                # scale, shift and gate of each of the two layers
        nn.init.zeros_(self.ada.weight)               # adaLN-Zero: the gates start at zero
        nn.init.zeros_(self.ada.bias)
        self.weights = None                           # the last table A, kept when record is set
        self.record = False

    def forward(self, x, c, C=None, mask=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(F.silu(c)).chunk(6, dim=-1)
        x = x + gate1[:, None] * self.attn(modulate(self.ln1(x), shift1, scale1))
        if self.cross:
            H, A = cross_attention(self.xattn, self.ln_cross(x), C, mask)
            x = x + H
            if self.record:
                self.weights = A.detach().float()
        return x + gate2[:, None] * self.ff(modulate(self.ln2(x), shift2, scale2))


class Generator(nn.Module):
    """The diffusion transformer on the pixels of the 28 by 56 images, returning the velocity of Lecture 5.

    With condition "cross" (this homework's generator) the prompt enters every block by cross-attention to all
    its vectors. With condition "pooled" there is no cross-attention: the prompt's h_eot, through a small network,
    is added to the vector of the time, and enters every block through adaLN-Zero only.
    """

    def __init__(self, d: int = 256, depth: int = 6, heads: int = 4, patch: int = 4, d_text: int = 128,
                 size: tuple[int, int] = (28, 56), condition: str = "cross"):
        super().__init__()
        self.patch, self.size, self.condition = patch, size, condition
        self.grid = (size[0] // patch, size[1] // patch)
        self.proj_in = nn.Linear(patch * patch, d)
        # Task 1 cuts and projects the patches here too. It expects a class token and one position vector for each
        # row of X: the generator has no class token, so both hold zeros in row 0, and that row is dropped.
        self.register_buffer("cls", torch.zeros(1, 1, d), persistent=False)
        positions = torch.cat([torch.zeros(1, d), grid_position(*self.grid, d)])
        self.register_buffer("pos", positions[None], persistent=False)
        self.time_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.text_proj = nn.Sequential(nn.Linear(d_text, d), nn.GELU(approximate="tanh"), nn.Linear(d, d))
        self.blocks = nn.ModuleList(GeneratorBlock(d, heads, cross=condition == "cross") for _ in range(depth))
        self.ln_out = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Linear(d, 2 * d)
        self.proj_out = nn.Linear(d, patch * patch)
        for m in (self.ada_out, self.proj_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.d = d
        self.config = dict(d=d, depth=depth, heads=heads, patch=patch, d_text=d_text, size=size, condition=condition)

    def unpatch(self, h: torch.Tensor) -> torch.Tensor:
        """Each token's P * P numbers become its patch of pixels again, shape (B, 1, H, W)."""
        P, (R, Q) = self.patch, self.grid
        return F.pixel_shuffle(h.transpose(1, 2).reshape(h.shape[0], P * P, R, Q), P)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, prompt: Prompt) -> torch.Tensor:
        with autocast(x_t.device):
            # your Task 1, with this network in the place of CLIP's image encoder: W_p a_i + b_p of every patch of
            # 4 by 4 pixels, plus its position embedding; row 0, the place of the class token, is left out
            h = clip_module.image_tokens(self, x_t)[:, 1:]
            c = self.time_mlp(sinusoid(1000 * t, self.d))
            C = None
            if self.condition == "cross":
                C = self.text_proj(prompt.states)
            else:
                c = c + self.text_proj(prompt.eot)
            for block in self.blocks:
                h = block(h, c, C, prompt.mask)
            shift, scale = self.ada_out(F.silu(c)).chunk(2, dim=-1)
            h = self.proj_out(modulate(self.ln_out(h), shift, scale))
        return self.unpatch(h.float())


def save_generator(model: Generator, path: str | Path, half: bool = False, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {k: (v.half() if half else v) for k, v in model.state_dict().items()}
    torch.save({"config": model.config, "state": state, **extra}, path)


def load_generator(path: str | Path, device: torch.device | str = "cpu") -> Generator:
    saved = torch.load(path, map_location=device)
    model = Generator(**saved["config"]).to(device)
    model.load_state_dict({k: v.float() for k, v in saved["state"].items()})
    return model.eval()


# ----------------------------------------------------------------------
# Training by flow matching, with the empty prompt for a share of the examples
# ----------------------------------------------------------------------
def train_generator(
    model: Generator,
    bank: TextBank,
    data: TwoDigits,
    steps: int,
    batch_size: int,
    learning_rate: float,
    generator: torch.Generator,
    p_uncond: float = 0.1,
    checkpoint_path: str | Path | None = None,
    print_every: int = 500,
    shortened_by_grader: bool = False,
) -> list[float]:
    """Train the generator by flow matching and return the loss of every step.

    At each step: a batch of images and their pair ids; for a share p_uncond of them the prompt is replaced by
    the empty prompt; one time per image, uniformly between 0 and 1; one draw of standard Gaussian noise; the
    squared error between the network's velocity at x_t = (1 - t) x0 + t eps and the velocity eps - x0 of the
    line. AdamW; the learning rate rises over the first 500 steps and then falls along a cosine to a tenth. On a
    CUDA GPU the network runs in float16 with loss scaling. The checkpoint and the grader's environment variable
    work as in train_clip.
    """
    if shortened_by_grader and "CS687_TRAINING_STEPS" in os.environ:
        steps = int(os.environ["CS687_TRAINING_STEPS"])
    device = next(model.parameters()).device
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        saved = torch.load(checkpoint_path, map_location=device)
        if saved.get("steps") == steps:
            model.load_state_dict(saved["state"])
            print(f"restored the trained generator from {checkpoint_path}")
            return saved["curve"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    warmup = min(500, max(1, steps // 10))
    curve = []
    model.train()
    for step in range(steps):
        rate = learning_rate * ((step + 1) / warmup if step < warmup
                                else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for group in optimizer.param_groups:
            group["lr"] = rate
        x0, pairs = data.batch(batch_size, generator)
        drop = torch.rand(batch_size, generator=generator, device=device) < p_uncond
        prompt = bank(torch.where(drop, torch.full_like(pairs, TextBank.EMPTY), pairs))
        t = torch.rand(batch_size, generator=generator, device=device)
        eps = torch.randn(x0.shape, generator=generator, device=device)
        times = t[:, None, None, None]
        x_t = (1 - times) * x0 + times * eps
        loss = F.mse_loss(model(x_t, t, prompt), eps - x0)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        curve.append(loss.item())
        if (step + 1) % print_every == 0 or step + 1 == steps:
            n = min(print_every, step + 1)
            print(f"step {step + 1:5d}   mean loss of the last {n} steps {sum(curve[-n:]) / n:.4f}")
    model.eval()
    if checkpoint_path is not None:
        save_generator(model, checkpoint_path, steps=steps, curve=curve)
    return curve


# ----------------------------------------------------------------------
# Sampling with Euler steps and guidance
# ----------------------------------------------------------------------
@torch.no_grad()
def sample(model: Generator, bank: TextBank, pairs: torch.Tensor, w: float, x1: torch.Tensor,
           steps: int = 50) -> torch.Tensor:
    """Images for the given pair ids, from the noise x1 at time 1, by `steps` Euler steps to time 0 with Task 5's
    guided velocity at strength w. The values are clamped to the range of the images, -1 to 1."""
    prompt = bank(pairs)
    empty = bank(torch.full_like(pairs, TextBank.EMPTY))
    times = torch.linspace(1, 0, steps + 1, device=x1.device)
    x = x1.clone()
    for i in range(steps):
        t, s = times[i], times[i + 1]
        v = guided_velocity(model, x, t.expand(len(x)), prompt, empty, w)
        x = x - (t - s) * v
    return x.clamp(-1, 1)


@torch.no_grad()
def cross_attention_maps(model: Generator, bank: TextBank, pairs: torch.Tensor, w: float, x1: torch.Tensor,
                         steps: int = 50) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample as `sample` does, and record the cross-attention weights given the prompt at every step.

    Returns the images and the weights, shape (depth, B, N_patch, T): for each block, each image, each patch and
    each token, the weight averaged over the heads (Task 4's A) and over the steps.
    """
    prompt = bank(pairs)
    empty = bank(torch.full_like(pairs, TextBank.EMPTY))
    times = torch.linspace(1, 0, steps + 1, device=x1.device)
    x, total = x1.clone(), None
    for i in range(steps):
        t, s = times[i], times[i + 1]
        for block in model.blocks:
            block.record = True
        model(x, t.expand(len(x)), prompt)
        for block in model.blocks:
            block.record = False
        weights = torch.stack([block.weights for block in model.blocks])
        total = weights if total is None else total + weights
        x = x - (t - s) * guided_velocity(model, x, t.expand(len(x)), prompt, empty, w)
    return x.clamp(-1, 1), total / steps
