"""Tests for Task 3: zero_shot_probs.

The notebook runs these for you. Each test reaches the function through the module, so that the version the
notebook attached is the one tested. The first test uses a stand-in for a trained CLIP whose vectors are known, so
that the probabilities can be worked out by hand. The second uses a small CLIP with random weights: it checks the
head that the sentences write, not what a trained CLIP knows.
"""

import math

import torch

from cs687 import clip as clip_module
from cs687.clip import CLIP
from cs687.data import caption_tokens

IMAGE_VECTORS = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
TEXT_VECTORS = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])


class KnownCLIP:
    """A stand-in for a trained CLIP with the three things the task names. Image b has the image vector
    IMAGE_VECTORS[b], a sentence whose first token is k has the text vector TEXT_VECTORS[k], and 1 / tau is log 4."""

    def encode_image(self, images):
        return IMAGE_VECTORS[: len(images)].clone()

    def encode_text(self, tokens):
        return TEXT_VECTORS[tokens[:, 0]].clone()

    def inv_tau(self):
        return torch.tensor(math.log(4.0))

    def __getattr__(self, name):
        raise AttributeError(
            f"This test's stand-in for CLIP has no '{name}'. The task asks for clip.encode_image, clip.encode_text "
            f"and clip.inv_tau() only."
        )


def small_clip():
    torch.manual_seed(0)
    model = CLIP(d=32, layers=1, heads=2, patch=7, d_joint=16).eval()
    with torch.no_grad():
        model.log_inv_tau.fill_(2.0)
    return model


def test_each_row_is_a_softmax_over_the_sentences_with_the_learned_temperature():
    images = torch.zeros(2, 1, 28, 56)
    sentences = torch.tensor([[0, 5, 5], [1, 5, 5], [2, 5, 5]])
    with torch.no_grad():
        probs = clip_module.zero_shot_probs(KnownCLIP(), images, sentences)
    assert tuple(probs.shape) == (2, 3), f"There are 2 images and 3 sentences, so the shape should be (2, 3), not {tuple(probs.shape)}."
    assert torch.allclose(probs.sum(-1), torch.ones(2), atol=1e-5), "Each row should hold probabilities that sum to one."
    # image 0 has the cosines 1, 0 and -1 with the three sentences, and image 1 has 0, 1 and 0; exp(log 4) = 4
    by_hand = torch.tensor([[16 / 21, 4 / 21, 1 / 21], [1 / 6, 4 / 6, 1 / 6]])
    assert torch.allclose(probs, by_hand, atol=1e-5), (
        f"Image 0 has the cosines 1, 0 and -1 with the three sentences and 1 / tau = log 4, so its scores u . t / tau "
        f"are log 4, 0 and -log 4, and their softmax is 16/21, 4/21 and 1/21. Image 1 has the cosines 0, 1 and 0, "
        f"which give 1/6, 4/6 and 1/6. Yours are {[round(v, 4) for v in probs[0].tolist()]} and "
        f"{[round(v, 4) for v in probs[1].tolist()]}. Row b should be the softmax over the sentences of the scores "
        f"of image b, with 1 / tau = clip.inv_tau()."
    )


def test_the_columns_follow_the_order_of_the_sentences():
    model = small_clip()
    images = torch.randn(2, 1, 28, 56)
    sentences = caption_tokens()[[10, 20, 30]]
    with torch.no_grad():
        probs = clip_module.zero_shot_probs(model, images, sentences)
        reordered = clip_module.zero_shot_probs(model, images, sentences[[2, 0, 1]])
    assert torch.allclose(reordered, probs[:, [2, 0, 1]], atol=1e-5), (
        "Column k should belong to sentence k: listing the sentences in another order should list the columns in "
        "the same order."
    )
