"""
The measures of "Judging generated images", with part a's CLIP as the judge.

CLIPScore and FID follow the notes. FID compares the mean and the covariance of the features of two sets of
images. The notes take the features from Inception, a network trained on photographs; this homework takes them from
part a's image encoder, the vector h_cls that it hands to its projection, because that network was trained on
exactly these images. The formula is the same; the values can be compared only with FIDs computed from the same
features and the same numbers of images. Task 6 is FID itself.

Two further measures read the images of one prompt: prompt accuracy, the share of generated images that part a's
CLIP, as a zero-shot classifier over the 100 captions, assigns to their own prompt; and the spread, the mean cosine
distance between the image vectors u of two images of the same prompt, which is zero when they are all alike.
"""

from __future__ import annotations

import torch

from cs687.clip import CLIP, image_features
from cs687.data import caption_tokens


# ----------------------------------------------------------------------
# Task 6: FID
# ----------------------------------------------------------------------
def fid(features_real: torch.Tensor, features_generated: torch.Tensor) -> float:
    """FID between two sets of feature vectors: the notes' formula, the squared Frechet distance between the two
    Gaussians that have the sets' means and covariances.

    The notes' subsection "Two sets of features": the means m_r and m_g of the two sets, their covariances
    Sigma_r and Sigma_g (torch.cov of the transposed features, one variable per row), and
    ||m_r - m_g||^2 + Tr(Sigma_r + Sigma_g - 2 (Sigma_r Sigma_g)^(1/2)). torch.cov divides by the number of
    vectors minus one, where the average in the notes divides by the number of vectors; the usual code for FID does
    the same, and the tests expect torch.cov. The square root of the product of the two covariances is supplied:
    sqrtm_product(Sigma_r, Sigma_g). Compute in float64.

    Args:
        features_real: shape (N_r, d), one feature vector of width d per real image.
        features_generated: shape (N_g, d), one feature vector of the same width per generated image.

    Returns:
        FID as a Python float.
    """
    raise NotImplementedError("Task 6: implement fid")


def sqrtm_product(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """The square root (A B)^(1/2) of the product of two covariance matrices, a matrix M with M M = A B.

    The notes do not derive it. It is computed as A^(1/2) (A^(1/2) B A^(1/2))^(1/2) A^(-1/2), whose middle factor is
    symmetric, so that its square root comes from an eigendecomposition. In float64.
    """
    A, B = torch.atleast_2d(A.double()), torch.atleast_2d(B.double())

    def sym_power(S: torch.Tensor, power: float) -> torch.Tensor:
        values, vectors = torch.linalg.eigh((S + S.T) / 2)
        floor = values.abs().max() * 1e-12
        values = values.clamp(min=floor)
        return vectors @ torch.diag(values ** power) @ vectors.T

    half = sym_power(A, 0.5)
    middle = sym_power(half @ B @ half, 0.5)
    return half @ middle @ sym_power(A, -0.5)


def clipscore(u: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """CLIPScore of each image and its prompt, 2.5 max(u . t, 0), from unit vectors of shape (N, d)."""
    return 2.5 * (u * t).sum(-1).clamp(min=0)


def spread(u: torch.Tensor, pairs: torch.Tensor) -> float:
    """The mean cosine distance 1 - u_i . u_j between two different images of the same prompt, over the prompts."""
    values = []
    for p in pairs.unique():
        group = u[pairs == p]
        k = len(group)
        if k > 1:
            similarity = group @ group.T
            values.append(1 - ((similarity.sum() - similarity.diagonal().sum()) / (k * (k - 1))).item())
    return sum(values) / len(values) if values else float("nan")


def judge(clip: CLIP, images: torch.Tensor, pairs: torch.Tensor, real_features: torch.Tensor | None = None) -> dict:
    """Prompt accuracy, CLIPScore, the spread and, with the features of real images, FID, of images made for
    the given pair ids, with `clip` as the judge."""
    features, u = image_features(clip, images)
    with torch.no_grad():
        texts = clip.encode_text(caption_tokens().to(images.device))
    chosen = (u @ texts.T).argmax(-1)
    result = {
        "prompt_accuracy": (chosen == pairs).float().mean().item(),
        "clipscore": clipscore(u, texts[pairs]).mean().item(),
        "spread": spread(u, pairs),
    }
    if real_features is not None:
        result["fid"] = fid(real_features, features)
    return result
