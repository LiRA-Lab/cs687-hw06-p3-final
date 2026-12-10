"""Tests for Task 4: cross_attention.

The notebook runs these for you. Each test reaches the function through the module, so that the version the
notebook attached is the one tested.
"""

import math

import torch

from cs687 import generator as generator_module
from cs687.blocks import Attention


def layer_and_inputs(heads=2, d=8, N=5, M=4, seed=0):
    torch.manual_seed(seed)
    layer = Attention(d, heads)
    X, C = torch.randn(3, N, d), torch.randn(3, M, d)
    mask = torch.ones(3, M, dtype=torch.bool)
    mask[1, -1] = False
    mask[2, -2:] = False
    return layer, X, C, mask


def wave(rows, width, step, phase=0.0):
    """A matrix built from a sine, with no random number, so that it is the same on every machine."""
    return torch.sin(torch.arange(rows * width, dtype=torch.float64) * step + phase).reshape(rows, width).float()


def layer_by_hand():
    """A layer of width 4 with two heads whose four matrices are multiples of the identity, with no biases:
    W_q = I, W_k = 2 I, W_v = 3 I and the output matrix I / 2. Then d_k = 2."""
    layer = Attention(4, 2)
    with torch.no_grad():
        for linear, scale in ((layer.q, 1.0), (layer.k, 2.0), (layer.v, 3.0), (layer.o, 0.5)):
            linear.weight.copy_(scale * torch.eye(4))
            linear.bias.zero_()
    return layer


def layer_of_waves():
    """A layer of width 4 with two heads whose four matrices and biases are all different and hold no zeros."""
    layer = Attention(4, 2)
    with torch.no_grad():
        for linear, step in ((layer.q, 0.9), (layer.k, 1.3), (layer.v, 0.7), (layer.o, 1.1)):
            linear.weight.copy_(wave(4, 4, step, 0.2))
            linear.bias.copy_(wave(1, 4, step, 1.0)[0] / 2)
    return layer


def test_the_shapes_of_H_and_A():
    layer, X, C, mask = layer_and_inputs()
    H, A = generator_module.cross_attention(layer, X, C, mask)
    assert tuple(H.shape) == (3, 5, 8), f"H should have the shape of X, (3, 5, 8), not {tuple(H.shape)}."
    assert tuple(A.shape) == (3, 5, 4), (
        f"A should have one row for each vector of X and one column for each vector of C, averaged over the heads: "
        f"(3, 5, 4), not {tuple(A.shape)}."
    )


def test_each_row_of_A_sums_to_one_and_the_padding_gets_no_weight():
    layer, X, C, mask = layer_and_inputs()
    _, A = generator_module.cross_attention(layer, X, C, mask)
    assert torch.allclose(A.sum(-1), torch.ones(3, 5), atol=1e-5), "Each row of A should be a softmax and sum to one."
    assert A[1, :, -1].abs().max().item() == 0 and A[2, :, -2:].abs().max().item() == 0, (
        "A padding position of C, where the mask is False, should get the weight zero in every row."
    )


def test_the_padding_does_not_change_H():
    layer, X, C, mask = layer_and_inputs()
    H, _ = generator_module.cross_attention(layer, X, C, mask)
    C_changed = C.clone()
    C_changed[2, -2:] = 100 * torch.randn(2, 8)
    H_changed, _ = generator_module.cross_attention(layer, X, C_changed, mask)
    assert torch.allclose(H, H_changed, atol=1e-5), (
        "Changing the vectors at padding positions of C should not change H, because they get no weight."
    )


def test_H_and_A_follow_the_notes_formulas_head_by_head():
    # One patch, two words and one padding position, worked out by hand for layer_by_hand().
    # Head 0 reads the first two numbers of each vector and head 1 the last two.
    X = torch.tensor([[[math.sqrt(2) / 2, 0.0, 0.0, 1.0]]])
    C = torch.tensor([[[math.log(3), 2.0, 4.0, 0.0], [0.0, 6.0, 8.0, 0.0], [50.0, 50.0, 50.0, 50.0]]])
    mask = torch.tensor([[True, True, False]])
    with torch.no_grad():
        H, A = generator_module.cross_attention(layer_by_hand(), X, C, mask)
    assert torch.allclose(A, torch.tensor([[[5 / 8, 3 / 8, 0.0]]]), atol=1e-5), (
        f"In head 0 the query (sqrt(2)/2, 0) meets the keys (2 log 3, 4) and (0, 12): the scores q . k / sqrt(d_k) "
        f"are log 3 and 0, so the weights are 3/4 and 1/4. In head 1 the query (0, 1) meets the keys (8, 0) and "
        f"(16, 0): both scores are 0, so the weights are 1/2 and 1/2. The padding gets no weight, and A is the mean "
        f"of the two heads' tables, (5/8, 3/8, 0). Yours is {[round(v, 4) for v in A[0, 0].tolist()]}."
    )
    by_hand = torch.tensor([[[1.125 * math.log(3), 4.5, 9.0, 0.0]]])
    assert torch.allclose(H, by_hand, atol=1e-4), (
        f"With those weights, head 0 mixes the values (3 log 3, 6) and (0, 18) into (2.25 log 3, 9), and head 1 "
        f"mixes (12, 0) and (24, 0) into (18, 0). Side by side and through the output matrix I / 2 they give "
        f"H = (1.125 log 3, 4.5, 9, 0) = {[round(v, 4) for v in by_hand[0, 0].tolist()]}. Yours is "
        f"{[round(v, 4) for v in H[0, 0].tolist()]}."
    )
    # Two patches and the same kind of prompt, for a layer whose four matrices all differ: the course's numbers.
    X, C = wave(2, 4, 0.8, 0.3)[None], wave(3, 4, 1.7, 0.5)[None]
    with torch.no_grad():
        H, A = generator_module.cross_attention(layer_of_waves(), X, C, mask)
    A_course = torch.tensor([[[0.606761, 0.393239, 0.0], [0.531884, 0.468116, 0.0]]])
    H_course = torch.tensor([[[0.661715, 0.693936, -0.431412, -0.473180], [0.668963, 0.706438, -0.446345, -0.476503]]])
    assert torch.allclose(A, A_course, atol=1e-4), (
        "A should be, for each head, softmax(Q K^T / sqrt(d_k)) with the queries from X through layer.q, the keys "
        "from C through layer.k, d_k the width of one head, and then the mean of the heads' tables. For a layer "
        f"whose matrices all differ, the course's A is {A_course[0].tolist()} and yours is "
        f"{[[round(v, 4) for v in row] for row in A[0].tolist()]}."
    )
    assert torch.allclose(H, H_course, atol=1e-4), (
        "H should be each head's A V, with the values from C through layer.v, the heads side by side, and then the "
        f"output matrix layer.o. For a layer whose matrices all differ, the course's H is {H_course[0].tolist()} "
        f"and yours is {[[round(v, 4) for v in row] for row in H[0].tolist()]}."
    )


def test_the_residual_is_not_added():
    layer, X, C, mask = layer_and_inputs()
    with torch.no_grad():
        layer.o.weight.zero_()
        layer.o.bias.zero_()
    H, _ = generator_module.cross_attention(layer, X, C, mask)
    assert H.abs().max().item() == 0, (
        "With a zero output matrix the layer should return zeros: X + H is formed in the block, not here."
    )
