"""
Part a: a small CLIP, trained from scratch on the two-digit images and their captions.

This module follows the Lecture 6 notes, part a. The image encoder is a vision transformer read at its class token,
"One vector to describe the whole image"; the text encoder is the transformer of Lecture 2 with the causal mask,
read at the end-of-text token, "Images paired with their captions"; learned linear maps take both outputs to one
width, and each output is divided by its length. Three functions are left for you to write: the tokens of an image
(Task 1), the loss over all the pairs of a batch (Task 2), and zero-shot classification (Task 3). The notebook
attaches your versions to this module in place of the stubs, so the encoders and the training loop call your code.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cs687.blocks import Block, autocast
from cs687.data import CAPTION_LENGTH, EOT, VOCAB, TwoDigits, caption_tokens


# ----------------------------------------------------------------------
# Task 1: an image as a sequence of tokens
# ----------------------------------------------------------------------
def image_tokens(encoder: "ImageEncoder", images: torch.Tensor) -> torch.Tensor:
    """The input matrix X of the vision transformer: the class token, then one row for each patch.

    The notes' subsections "Patches of pixels as tokens", "The position of a patch" and "One vector to describe
    the whole image". Cut each image into patches of encoder.patch by encoder.patch pixels that do not overlap.
    Number the patches row by row, starting at the top left, and unroll each patch into the vector a_i of its
    pixels, row by row inside the patch. Then:

    1. project every patch vector with encoder.proj_in, the patch projection W_p a_i + b_p, an nn.Linear;
    2. put the class token encoder.cls, a parameter of shape (1, 1, d_model), in front of the patches of every
       image, as row 0;
    3. add the position embeddings encoder.pos, a parameter of shape (1, N_patch + 1, d_model), whose row 0
       belongs to the class token and row i + 1 to patch i. (The notes add position embeddings to the patches
       only; the class token is learned, so one more learned vector added to it changes nothing in what the
       encoder can compute.)

    The generator of part b calls this function too, with itself in the place of the encoder, patches of 4 by 4
    pixels, and zeros for the class token, whose row it drops. So take the size of a patch from encoder.patch and
    the size of the image from the images.

    Args:
        encoder: the ImageEncoder, with the attributes patch, proj_in, cls and pos.
        images: shape (B, 1, H, W), with H and W multiples of encoder.patch.

    Returns:
        X, shape (B, N_patch + 1, d_model), with N_patch = (H / P)(W / P).
    """
    raise NotImplementedError("Task 1: implement image_tokens")


# ----------------------------------------------------------------------
# Task 2: the loss over all the pairs of a batch
# ----------------------------------------------------------------------
def clip_loss(u: torch.Tensor, t: torch.Tensor, inv_tau: torch.Tensor) -> torch.Tensor:
    """CLIP's loss of one batch, L_CLIP, the mean of the image losses and the caption losses.

    The notes' subsection "A loss over all the pairs of a batch". Row n of u and row n of t belong to the same
    pair. Form the table S of the scores S_mn = u_m . t_n / tau, take the cross-entropy of each row at its
    diagonal entry (the loss of each image over all the captions) and of each column at its diagonal entry (the
    loss of each caption over all the images), and return half the mean of the first plus half the mean of the
    second.

    Args:
        u: shape (B, d), the image vectors, each of length one.
        t: shape (B, d), the text vectors, each of length one.
        inv_tau: a tensor with one value, 1 / tau, which keeps its gradient.

    Returns:
        A tensor with one value, which keeps its gradient.
    """
    raise NotImplementedError("Task 2: implement clip_loss")


# ----------------------------------------------------------------------
# Task 3: classes named in words
# ----------------------------------------------------------------------
def zero_shot_probs(clip: "CLIP", images: torch.Tensor, sentence_tokens: torch.Tensor) -> torch.Tensor:
    """The probability of each class for each image, with one sentence for each class.

    The notes' subsection "Classes named in words". The text vectors of the sentences, clip.encode_text, are the
    columns of the head W_head; the image vector of each image is clip.encode_image; the temperature is the one
    CLIP learned, clip.inv_tau(), held fixed. The probabilities of the classes are the softmax of
    W_head^T u / tau for each image.

    Args:
        clip: a trained CLIP.
        images: shape (B, 1, H, W).
        sentence_tokens: shape (n_classes, T), the tokens of one sentence per class.

    Returns:
        Shape (B, n_classes): row b holds the probabilities of the classes for image b, in the order of the
        sentences, and sums to one.
    """
    raise NotImplementedError("Task 3: implement zero_shot_probs")


# ----------------------------------------------------------------------
# The two encoders and CLIP
# ----------------------------------------------------------------------
class ImageEncoder(nn.Module):
    """A vision transformer read at its class token: Task 1's tokens, the blocks without a mask, a last
    normalisation, and the output vector h_cls of row 0."""

    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, patch: int = 7, size: tuple[int, int] = (28, 56)):
        super().__init__()
        self.patch = patch
        self.grid = (size[0] // patch, size[1] // patch)
        n_patch = self.grid[0] * self.grid[1]
        self.proj_in = nn.Linear(patch * patch, d)                     # W_p and b_p
        self.cls = nn.Parameter(0.02 * torch.randn(1, 1, d))           # x_cls
        self.pos = nn.Parameter(0.02 * torch.randn(1, n_patch + 1, d))  # learned position embeddings
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = image_tokens(self, images)
        for block in self.blocks:
            x = block(x)
        return self.ln(x)[:, 0]                                         # h_cls


class TextEncoder(nn.Module):
    """The transformer of Lecture 2 with the causal mask, read at the end-of-text token."""

    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, length: int = CAPTION_LENGTH):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), d)                       # W_e
        self.pos = nn.Parameter(0.01 * torch.randn(1, length, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.register_buffer("causal", torch.ones(length, length, dtype=torch.bool).tril(), persistent=False)

    def states(self, tokens: torch.Tensor) -> torch.Tensor:
        """The output vector at every token, shape (B, T, d): the vectors that the generator of part b reads."""
        T = tokens.shape[1]
        x = self.embed(tokens) + self.pos[:, :T]
        for block in self.blocks:
            x = block(x, mask=self.causal[:T, :T])
        return self.ln(x)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        states = self.states(tokens)
        end = (tokens == EOT).int().argmax(dim=-1)
        return states[torch.arange(len(states), device=states.device), end]   # h_eot


class CLIP(nn.Module):
    """The two encoders, the learned maps to the shared width, and the learned temperature, 1 / tau at most 100."""

    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, patch: int = 7, d_joint: int = 128):
        super().__init__()
        self.image = ImageEncoder(d, layers, heads, patch)
        self.text = TextEncoder(d, layers, heads)
        self.W_img = nn.Linear(d, d_joint, bias=False)
        self.W_txt = nn.Linear(d, d_joint, bias=False)
        self.log_inv_tau = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.config = dict(d=d, layers=layers, heads=heads, patch=patch, d_joint=d_joint)

    def inv_tau(self) -> torch.Tensor:
        """1 / tau, learned from 1 / 0.07 and never above 100, as in CLIP."""
        return self.log_inv_tau.clamp(max=math.log(100.0)).exp()

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """The unit image vectors u, shape (B, d_joint)."""
        with autocast(images.device):
            h = self.image(images)
        return F.normalize(self.W_img(h.float()), dim=-1)

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        """The unit text vectors t, shape (B, d_joint)."""
        with autocast(tokens.device):
            h = self.text(tokens)
        return F.normalize(self.W_txt(h.float()), dim=-1)


def image_features(clip: CLIP, images: torch.Tensor, batch: int = 1000) -> tuple[torch.Tensor, torch.Tensor]:
    """h_cls and the unit image vector u of every image, computed in batches without gradients."""
    hs, us = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = images[i:i + batch]
            with autocast(x.device):
                h = clip.image(x).float()
            hs.append(h)
            us.append(F.normalize(clip.W_img(h), dim=-1))
    return torch.cat(hs), torch.cat(us)


def save_clip(clip: CLIP, path: str | Path, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": clip.config, "state": clip.state_dict(), **extra}, path)


def load_clip(path: str | Path, device: torch.device | str = "cpu") -> CLIP:
    saved = torch.load(path, map_location=device)
    clip = CLIP(**saved["config"]).to(device)
    clip.load_state_dict({k: v.float() for k, v in saved["state"].items()})
    return clip.eval()


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train_clip(
    clip: CLIP,
    data: TwoDigits,
    steps: int,
    batch_size: int,
    learning_rate: float,
    generator: torch.Generator,
    order_blind: bool = False,
    checkpoint_path: str | Path | None = None,
    print_every: int = 500,
    shortened_by_grader: bool = False,
) -> dict[str, list[float]]:
    """Train CLIP with Task 2's loss on batches of `data`, with AdamW, and return the history of every step.

    The learning rate rises over the first 200 steps and then falls along a cosine to zero; weight decay 0.1 on
    the matrices. On a CUDA GPU the forward pass runs in float16 with loss scaling. With order_blind, the batches
    never hold a pair together with its swap (TwoDigits.batch).

    The history holds, for every step: the loss; the accuracy inside the batch, the share of images whose own
    caption has the highest score in its row of S, a tie going to the first of the tied captions; 1 / tau; and three
    numbers that depend on the batch alone, with c the number of copies of an image's caption in the batch, the
    caption itself counted: the mean of c over the images, the mean of log c, and the mean of 1 / c. With a
    checkpoint path, the trained parameters and the history are saved at
    the end, and a later call with the same number of steps and the same sampler restores them in place of
    training again. When shortened_by_grader is true, the environment variable CS687_TRAINING_STEPS, which the
    grader sets, replaces the number of steps.
    """
    if shortened_by_grader and "CS687_TRAINING_STEPS" in os.environ:
        steps = int(os.environ["CS687_TRAINING_STEPS"])
    device = next(clip.parameters()).device
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        saved = torch.load(checkpoint_path, map_location=device)
        if saved.get("steps") == steps and saved.get("order_blind") == order_blind and "log_copies" in saved["history"]:
            clip.load_state_dict(saved["state"])
            print(f"restored the trained CLIP from {checkpoint_path}")
            return saved["history"]
    tokens = caption_tokens().to(device)
    matrices = [p for p in clip.parameters() if p.dim() >= 2]
    others = [p for p in clip.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": matrices, "weight_decay": 0.1}, {"params": others, "weight_decay": 0.0}],
                                  lr=learning_rate, betas=(0.9, 0.98), eps=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = {"loss": [], "batch_accuracy": [], "inv_tau": [], "copies": [], "log_copies": [], "inverse_copies": []}
    warmup = min(200, max(1, steps // 10))
    clip.train()
    for step in range(steps):
        rate = learning_rate * ((step + 1) / warmup if step < warmup
                                else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for group in optimizer.param_groups:
            group["lr"] = rate
        images, pairs = data.batch(batch_size, generator, order_blind=order_blind)
        u, t = clip.encode_image(images), clip.encode_text(tokens[pairs])
        inv_tau = clip.inv_tau()
        loss = clip_loss(u, t, inv_tau)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(clip.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            S = u @ t.T
            history["loss"].append(loss.item())
            history["batch_accuracy"].append((S.argmax(1) == torch.arange(len(S), device=device)).float().mean().item())
            history["inv_tau"].append(inv_tau.item())
            c = (pairs[:, None] == pairs[None, :]).float().sum(1)
            history["copies"].append(c.mean().item())
            history["log_copies"].append(c.log().mean().item())
            history["inverse_copies"].append((1 / c).mean().item())
        if (step + 1) % print_every == 0 or step + 1 == steps:
            n = min(print_every, step + 1)
            print(f"step {step + 1:5d}   mean loss of the last {n} steps {sum(history['loss'][-n:]) / n:.3f}   "
                  f"1/tau {history['inv_tau'][-1]:.1f}")
    clip.eval()
    if checkpoint_path is not None:
        save_clip(clip, checkpoint_path, steps=steps, order_blind=order_blind, history=history)
    return history
