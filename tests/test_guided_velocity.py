"""Tests for Task 5: guided_velocity.

The notebook runs these for you. Each test reaches the function through the module, so that the version the
notebook attached is the one tested. A stand-in for the network returns a known velocity for each prompt and
records how it was called.
"""

import torch

from cs687 import generator as generator_module


class StandIn:
    def __init__(self):
        self.calls = []

    def __call__(self, x_t, t, prompt):
        self.calls.append((x_t, t, prompt))
        return x_t * 0 + (3.0 if prompt == "the prompt" else -1.0) + t[:, None, None, None]


def inputs():
    g = torch.Generator().manual_seed(0)
    return torch.randn(4, 1, 28, 56, generator=g), torch.rand(4, generator=g)


def test_the_network_reads_the_same_images_and_times_once_with_each_prompt():
    model, (x_t, t) = StandIn(), inputs()
    generator_module.guided_velocity(model, x_t, t, "the prompt", "the empty prompt", 2.0)
    prompts = sorted(call[2] for call in model.calls)
    assert prompts == ["the empty prompt", "the prompt"], (
        f"The network should be called twice, once with the prompt and once with the empty prompt; it was called "
        f"with {prompts}."
    )
    for x, times, _ in model.calls:
        assert torch.equal(x, x_t) and torch.equal(times, t), "Both calls should read the same noisy images and times."


def test_the_two_velocities_are_combined_with_the_weights_one_minus_w_and_w():
    x_t, t = inputs()
    conditional = 3.0 + t[:, None, None, None] + 0 * x_t
    unconditional = -1.0 + t[:, None, None, None] + 0 * x_t
    for w in (0.0, 1.0, 1.5, 4.0):
        v = generator_module.guided_velocity(StandIn(), x_t, t, "the prompt", "the empty prompt", w)
        expected = (1 - w) * unconditional + w * conditional
        assert torch.allclose(v, expected, atol=1e-6), (
            f"At w = {w:g} the guided velocity should be (1 - w) v(empty) + w v(prompt); w = 1 gives the velocity "
            f"given the prompt alone and w = 0 the velocity given the empty prompt."
        )
