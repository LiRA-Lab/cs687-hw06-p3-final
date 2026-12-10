"""Tests for Task 1: image_tokens.

The notebook runs these for you. Each test reaches the function through the module, so that the version the
notebook attached is the one tested.
"""

import torch

from cs687 import clip as clip_module
from cs687.clip import ImageEncoder


def small_encoder(d=49):
    """An encoder of 14 by 28 pixel images with patches of 7 by 7, so 2 rows of 4 patches."""
    torch.manual_seed(0)
    return ImageEncoder(d=d, layers=1, heads=1, patch=7, size=(14, 28))


def numbered_images():
    """Two images of 14 by 28 pixels. In the first, the pixel in row y and column x holds the number 28 y + x; the
    second holds the same numbers plus 1000."""
    first = torch.arange(14 * 28, dtype=torch.float32).reshape(1, 1, 14, 28)
    return torch.cat([first, first + 1000.0])


def test_the_result_has_one_row_for_the_class_token_and_one_for_each_patch():
    encoder = ImageEncoder(d=32, layers=1, heads=1, patch=7)
    X = clip_module.image_tokens(encoder, torch.randn(3, 1, 28, 56))
    assert tuple(X.shape) == (3, 33, 32), (
        f"Images of 28 by 56 pixels with patches of 7 give 32 patches, so X should have the shape (3, 33, 32), "
        f"the class token and the 32 patches; it has the shape {tuple(X.shape)}."
    )
    encoder = ImageEncoder(d=8, layers=1, heads=1, patch=4, size=(8, 12))
    X = clip_module.image_tokens(encoder, torch.randn(2, 1, 8, 12))
    assert tuple(X.shape) == (2, 7, 8), (
        f"Images of 8 by 12 pixels with patches of 4 give 6 patches, so X should have the shape (2, 7, 8); it has "
        f"the shape {tuple(X.shape)}. The size of a patch is encoder.patch, and the generator of part b calls this "
        f"function with patches of 4."
    )


def test_the_patches_come_in_reading_order_with_their_pixels_row_by_row():
    encoder = small_encoder()
    with torch.no_grad():
        encoder.proj_in.weight.copy_(torch.eye(49))
        encoder.proj_in.bias.zero_()
        encoder.pos.zero_()
    X = clip_module.image_tokens(encoder, numbered_images())
    # (row of X, entry of that row) -> the number of the pixel that belongs there in the first image
    expected = {(1, 0): 0, (1, 1): 1, (1, 6): 6, (1, 7): 28, (1, 48): 174, (2, 0): 7, (4, 0): 21,
                (5, 0): 196, (5, 8): 225, (8, 48): 391}
    for (row, entry), pixel in expected.items():
        assert X[0, row, entry].item() == pixel, (
            f"With the patch projection set to the identity, row {row} of X is the vector of patch {row - 1}. Its "
            f"entry {entry} should be the pixel numbered {pixel}, in row {pixel // 28} and column {pixel % 28} of "
            f"the image, but it is the pixel numbered {X[0, row, entry].item():g}. The patches are numbered row by "
            f"row from the top left, and each patch is unrolled row by row."
        )
    assert X[1, 5, 8].item() == 1225, "Each image of the batch should give its own patches."


def test_the_class_token_is_row_zero():
    encoder = small_encoder()
    with torch.no_grad():
        encoder.pos.zero_()
    X = clip_module.image_tokens(encoder, torch.randn(2, 1, 14, 28))
    assert torch.allclose(X[:, 0], encoder.cls[0, 0].expand(2, -1), atol=1e-6), (
        "Row 0 of X should be the class token encoder.cls, the same for every image, when the position embeddings "
        "are zero."
    )


def test_the_patch_projection_and_the_position_embeddings_are_applied():
    encoder = small_encoder(d=16)
    with torch.no_grad():
        encoder.pos.normal_()
        X_zeros = clip_module.image_tokens(encoder, torch.zeros(2, 1, 14, 28))
        X_ones = clip_module.image_tokens(encoder, torch.ones(2, 1, 14, 28))
    assert torch.allclose(X_zeros[:, 0], (encoder.cls[0, 0] + encoder.pos[0, 0]).expand(2, -1), atol=1e-6), (
        "Row 0 of X should be the class token plus row 0 of encoder.pos."
    )
    assert torch.allclose(X_zeros[:, 1:], (encoder.proj_in.bias + encoder.pos[0, 1:]).expand(2, -1, -1), atol=1e-6), (
        "In an image of zeros every patch vector a_i is zero, so row i + 1 of X should be the bias b_p of the patch "
        "projection plus row i + 1 of encoder.pos."
    )
    assert torch.allclose(X_ones[:, 1:] - X_zeros[:, 1:], encoder.proj_in.weight.sum(dim=1).expand(2, 8, -1), atol=1e-5), (
        "In an image of ones every patch vector a_i is all ones, so W_p a_i should be the sum of the columns of W_p "
        "for every patch. Each patch should pass through encoder.proj_in."
    )


def test_the_class_token_and_the_positions_are_learned():
    encoder = small_encoder(d=16)
    clip_module.image_tokens(encoder, torch.randn(2, 1, 14, 28)).sum().backward()
    for name in ("cls", "pos"):
        assert getattr(encoder, name).grad is not None, (
            f"encoder.{name} should receive a gradient: use the parameter itself, not a copy of its values."
        )
    assert encoder.proj_in.weight.grad is not None, "The patch projection encoder.proj_in should receive a gradient."
