"""Tests for Task 2: clip_loss.

The notebook runs these for you. Each test reaches the function through the module, so that the version the
notebook attached is the one tested.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from cs687 import clip as clip_module


def unit(rows, width, seed):
    return F.normalize(torch.randn(rows, width, generator=torch.Generator().manual_seed(seed)), dim=-1)


def wave(rows, width, step, phase=0.0):
    """Unit vectors built from a sine, with no random number, so that they are the same on every machine."""
    values = torch.sin(torch.arange(rows * width, dtype=torch.float64) * step + phase).reshape(rows, width).float()
    return F.normalize(values, dim=-1)


def test_the_loss_follows_the_notes_formula():
    axes = torch.eye(3)
    loss = clip_module.clip_loss(axes, axes.clone(), torch.tensor(2.0))
    assert loss.dim() == 0, f"The loss should be a tensor with one value, not of shape {tuple(loss.shape)}."
    by_hand = math.log(1 + 2 * math.exp(-2.0))
    assert loss.item() == pytest.approx(by_hand, abs=1e-5), (
        f"Three pairs whose vectors are the three axes have the cosine 1 on the diagonal of the table and 0 "
        f"elsewhere. With 1 / tau = 2 every row and every column holds the scores 2, 0 and 0, so every image and "
        f"every caption has the loss log(1 + 2 exp(-2)) = {by_hand:.4f}, and so has the batch; yours is "
        f"{loss.item():.4f}."
    )
    loss = clip_module.clip_loss(wave(5, 8, 0.37), wave(5, 8, 0.53, 1.0), torch.tensor(7.0))
    assert loss.item() == pytest.approx(5.372378, abs=1e-4), (
        f"For this batch of five pairs with 1 / tau = 7 the course's loss is 5.3724, and yours is {loss.item():.4f}. "
        f"The loss should be the mean over the images of each image's cross-entropy over all the captions, plus the "
        f"mean over the captions of each caption's cross-entropy over all the images, each half weighted, with the "
        f"scores u_m . t_n multiplied by 1 / tau."
    )


def test_both_directions_count_equally():
    u, t = unit(6, 8, 2), unit(6, 8, 3)
    forward = clip_module.clip_loss(u, t, torch.tensor(5.0)).item()
    backward = clip_module.clip_loss(t, u, torch.tensor(5.0)).item()
    assert forward == pytest.approx(backward, abs=1e-5), (
        "Exchanging the images and the captions transposes the table S, so a loss that averages the rows and the "
        "columns equally does not change. Both directions should enter with the weight one half."
    )


def test_equal_scores_give_the_log_of_the_batch_size():
    u = F.normalize(torch.ones(8, 4), dim=-1)
    loss = clip_module.clip_loss(u, u.clone(), torch.tensor(10.0))
    assert loss.item() == pytest.approx(math.log(8), abs=1e-5), (
        f"When every score of the batch is equal, every caption is as likely as the right one, so the loss should "
        f"be log B = {math.log(8):.4f}, not {loss.item():.4f}."
    )


def test_the_temperature_keeps_its_gradient():
    u, t = unit(4, 8, 4), unit(4, 8, 5)
    inv_tau = torch.tensor(3.0, requires_grad=True)
    clip_module.clip_loss(u, t, inv_tau).backward()
    assert inv_tau.grad is not None and inv_tau.grad.abs().item() > 0, (
        "The loss should keep its gradient with respect to 1 / tau, because CLIP learns the temperature."
    )
