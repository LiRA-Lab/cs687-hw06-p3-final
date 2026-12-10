"""CS 687 Homework 6: a small CLIP trained from scratch, and a diffusion transformer steered by its text encoder."""

# Check the documented minimum before importing the course modules.
import sys as _sys

if _sys.version_info < (3, 10):
    raise RuntimeError(
        "This repository requires Python 3.10 or later. "
        "The current interpreter is "
        + ".".join(str(_part) for _part in _sys.version_info[:3])
        + f" at {_sys.executable}."
    )

from cs687.data import (
    CAPTION_LENGTH,
    EMPTY_PROMPT,
    EOT,
    HELD_OUT,
    HELD_OUT_IDS,
    NUMBERS,
    PAD,
    VOCAB,
    TwoDigits,
    caption,
    caption_tokens,
    swapped,
    tokenize,
)
from cs687.blocks import Attention, Block, merge_heads, split_heads
from cs687.clip import (
    CLIP,
    ImageEncoder,
    TextEncoder,
    clip_loss,
    image_features,
    image_tokens,
    load_clip,
    save_clip,
    train_clip,
    zero_shot_probs,
)
from cs687.generator import (
    Generator,
    Prompt,
    TextBank,
    cross_attention,
    cross_attention_maps,
    guided_velocity,
    load_generator,
    sample,
    train_generator,
)
from cs687.measures import clipscore, fid, judge, spread, sqrtm_product

__all__ = [
    "CAPTION_LENGTH", "EMPTY_PROMPT", "EOT", "HELD_OUT", "HELD_OUT_IDS", "NUMBERS", "PAD", "VOCAB", "TwoDigits",
    "caption", "caption_tokens", "swapped", "tokenize",
    "Attention", "Block", "merge_heads", "split_heads",
    "CLIP", "ImageEncoder", "TextEncoder", "clip_loss", "image_features", "image_tokens", "load_clip", "save_clip",
    "train_clip", "zero_shot_probs",
    "Generator", "Prompt", "TextBank", "cross_attention", "cross_attention_maps", "guided_velocity",
    "load_generator", "sample", "train_generator",
    "clipscore", "fid", "judge", "spread", "sqrtm_product",
]
