"""
The data of both parts: two MNIST digits side by side, with a caption that says which digit is on which side.

An image is 28 pixels high and 56 wide, one channel, with values from -1 to 1: a handwritten digit of class a on
the left and one of class b on the right. Its caption is "a three on the left and a seven on the right", with "an"
before "eight". There are 100 ordered pairs (a, b). Ten of them, (i, i+3 mod 10), never appear in training,
neither as an image nor as a caption: every digit is held out once on each side, and the swap of every held-out
pair is trained on.

MNIST's 60,000 training digits are split: the first 50,000 are drawn for training, the last 10,000 for every
measurement on held-out images. A pair is identified by its id a * 10 + b.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
VOCAB = ["<pad>", "<eot>", "a", "an", "on", "the", "left", "and", "right"] + NUMBERS
TOKEN = {word: i for i, word in enumerate(VOCAB)}
PAD, EOT = TOKEN["<pad>"], TOKEN["<eot>"]
CAPTION_LENGTH = 12          # 11 words and the end-of-text token
HELD_OUT = [(i, (i + 3) % 10) for i in range(10)]
HELD_OUT_IDS = [a * 10 + b for a, b in HELD_OUT]


def caption(a: int, b: int) -> str:
    """The caption of the pair with the digit a on the left and the digit b on the right."""
    def article(d: int) -> str:
        return "an" if d == 8 else "a"
    return f"{article(a)} {NUMBERS[a]} on the left and {article(b)} {NUMBERS[b]} on the right"


def tokenize(text: str, length: int = CAPTION_LENGTH) -> list[int]:
    """One token per word, then the end-of-text token, then padding up to `length`."""
    ids = [TOKEN[word] for word in text.split()] + [EOT]
    if len(ids) > length:
        raise ValueError(f"{text!r} has more than {length - 1} words")
    return ids + [PAD] * (length - len(ids))


def caption_tokens() -> torch.Tensor:
    """The tokens of the 100 captions, shape (100, 12), row a * 10 + b."""
    return torch.tensor([tokenize(caption(a, b)) for a in range(10) for b in range(10)])


EMPTY_PROMPT = tokenize("")  # the empty prompt: the end-of-text token alone, then padding


def swapped(pairs: torch.Tensor) -> torch.Tensor:
    """The id of each pair with its two digits exchanged."""
    return (pairs % 10) * 10 + pairs // 10


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


class TwoDigits:
    """Draws images of two digits, and their pair ids, from one part of MNIST, on one device.

    split is "train" (the first 50,000 digits, without the ten held-out pairs) or "test" (the last 10,000
    digits, all 100 pairs).
    """

    def __init__(self, split: str, device: torch.device | str = "cpu", data_dir: Path = DATA_DIR):
        images = _read_idx(Path(data_dir) / "train-images-idx3-ubyte.gz")
        labels = _read_idx(Path(data_dir) / "train-labels-idx1-ubyte.gz")
        part = slice(0, 50_000) if split == "train" else slice(50_000, 60_000)
        x = torch.tensor(images[part], dtype=torch.float32) / 127.5 - 1.0
        y = torch.tensor(labels[part], dtype=torch.long)
        order = torch.argsort(y, stable=True)
        self.device = torch.device(device)
        self.digits = x[order].to(self.device)                 # sorted by class
        counts = torch.bincount(y, minlength=10)
        self.counts = counts.to(self.device)
        self.offsets = (torch.cumsum(counts, 0) - counts).to(self.device)
        held = HELD_OUT_IDS if split == "train" else []
        self.pairs = torch.tensor([p for p in range(100) if p not in held], device=self.device)

    def _digits_of(self, classes: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        u = torch.rand(classes.shape, generator=generator, device=self.device)
        return self.digits[self.offsets[classes] + (u * self.counts[classes]).long()]

    def images_of(self, pairs: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """One image for each pair id, with a random handwritten digit for each side, shape (n, 1, 28, 56)."""
        pairs = pairs.to(self.device)
        return torch.cat([self._digits_of(pairs // 10, generator), self._digits_of(pairs % 10, generator)], dim=-1)[:, None]

    def batch(self, n: int, generator: torch.Generator, order_blind: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """n images and their pair ids, the pairs drawn uniformly from this split's pairs.

        With order_blind, one orientation of every two-digit pair is chosen at random for the batch, and only that
        orientation can be drawn: a batch never holds a pair together with its swap. A pair of two equal digits is
        its own swap and can always be drawn; a held-out pair leaves its swap as the only orientation.
        """
        candidates = self.pairs
        if order_blind:
            a, b = candidates // 10, candidates % 10
            low, high = torch.minimum(a, b), torch.maximum(a, b)
            flip = torch.rand(100, generator=generator, device=self.device) < 0.5
            keep = (a == b) | (flip[low * 10 + high] == (a < b))
            keep |= ~torch.isin(swapped(candidates), self.pairs)  # its swap cannot be drawn anyway
            candidates = candidates[keep]
        pairs = candidates[torch.randint(len(candidates), (n,), generator=generator, device=self.device)]
        return self.images_of(pairs, generator), pairs
