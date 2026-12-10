"""Tests for Task 6: fid.

The notebook runs these for you. Each test reaches the function through the module, so that the version the
notebook attached is the one tested.
"""

import pytest
import torch

from cs687 import measures


def features(n, d, seed, scale=1.0, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    mixing = torch.randn(d, d, generator=g) / d ** 0.5
    return (torch.randn(n, d, generator=g) @ mixing) * scale + shift


def test_a_set_against_itself_gives_zero():
    a = features(500, 6, 0)
    value = measures.fid(a, a.clone())
    assert isinstance(value, float), f"fid should return a Python float, not {type(value).__name__}."
    assert value == pytest.approx(0.0, abs=1e-6), (
        f"Two sets with the same mean and the same covariance should be at the distance zero, not {value:.6f}."
    )


def test_moving_one_set_adds_the_squared_distance_of_the_means():
    a = features(500, 6, 1)
    shift = torch.tensor([1.0, -2.0, 0.5, 0.0, 0.0, 3.0])
    value = measures.fid(a, a + shift)
    assert value == pytest.approx(float(shift.pow(2).sum()), rel=1e-6), (
        "Adding the same vector to every feature of one set leaves its covariance unchanged, so FID should be the "
        "squared distance between the two means, ||m_r - m_g||^2."
    )


def test_scaling_one_set_by_c_gives_one_minus_c_squared_times_the_trace():
    real = features(600, 5, 2).double()
    real = real - real.mean(0)
    c = 0.4
    expected = (1 - c) ** 2 * float(torch.trace(torch.cov(real.T)))
    assert measures.fid(real, c * real) == pytest.approx(expected, rel=1e-6), (
        "For a set with mean zero and the same set multiplied by c, the means agree, Sigma_g = c^2 Sigma_r and "
        "(Sigma_r Sigma_g)^(1/2) = c Sigma_r, so FID should be (1 - c)^2 Tr(Sigma_r), with the covariances of "
        "torch.cov, which divides by the number of vectors minus one."
    )


def axis_points(scales):
    """Two points on each axis, at plus and minus the axis's scale: a set with the mean zero and a diagonal
    covariance, whose variance on axis i is 2 scale_i^2 / (N - 1) with N = 2 len(scales) points."""
    rows = []
    for i, scale in enumerate(scales):
        for sign in (1.0, -1.0):
            row = [0.0] * len(scales)
            row[i] = sign * scale
            rows.append(row)
    return torch.tensor(rows)


def wave(rows, width, step, phase=0.0):
    """A matrix built from a sine, with no random number, so that it is the same on every machine."""
    return torch.sin(torch.arange(rows * width, dtype=torch.float64) * step + phase).reshape(rows, width).float()


def test_the_trace_term_uses_the_square_root_of_the_product():
    value = measures.fid(axis_points([1.0, 2.0, 3.0]), axis_points([2.0, 2.0, 1.0]))
    assert value == pytest.approx(2.0, rel=1e-6), (
        f"Both sets have the mean zero and diagonal covariances, with the variances 0.4, 1.6 and 3.6 in the first "
        f"and 1.6, 1.6 and 0.4 in the second, from torch.cov. For diagonal covariances the trace term is the sum "
        f"over the axes of the squared difference of the standard deviations, 0.4 + 0 + 1.6 = 2.0. Yours is "
        f"{value:.6f}."
    )
    a = wave(60, 4, 0.61) + 0.5 * wave(60, 4, 0.17, 2.0)
    b = 1.7 * wave(50, 4, 0.43, 1.0) + 0.3
    value = measures.fid(a, b)
    assert value == pytest.approx(1.166922, rel=1e-5), (
        f"For two sets whose covariances are not diagonal the course's FID is 1.166922, and yours is {value:.6f}. "
        f"FID should be ||m_r - m_g||^2 + Tr(Sigma_r + Sigma_g - 2 (Sigma_r Sigma_g)^(1/2)), with the covariances "
        f"from torch.cov and the square root of the matrix product from the supplied sqrtm_product."
    )
