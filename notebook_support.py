"""Operational helpers used by the Homework 6 student notebook.

The notebook keeps the assessed code and the demonstrations visible. This module holds only the setup, the checks
of the guided calculations, the plots, and the running of the public tests, none of which students are asked to
write.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Callable


def prepare_notebook(repo_root: Path) -> Path:
    """Enter the repository, install its requirements, and make it importable."""
    repo_root = repo_root.resolve()
    required = (repo_root / "cs687", repo_root / "tests", repo_root / "requirements.txt")
    if not required[0].is_dir() or not required[1].is_dir() or not required[2].is_file():
        raise RuntimeError(
            "The notebook setup did not locate a Homework 6 repository containing cs687/, tests/, and requirements.txt."
        )
    os.chdir(repo_root)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
    root_text = str(repo_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    print("ready")
    return repo_root


def pick_device() -> "torch.device":
    """A CUDA device when the runtime has one, then a Mac's GPU, otherwise the processor."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_size(n: int, under_grading: int) -> int:
    """n, or the smaller number under_grading when the grader reruns the notebook with short trainings."""
    return under_grading if "CS687_TRAINING_STEPS" in os.environ else n


def _is_incomplete(function: Callable[..., object]) -> bool:
    return "NotImplementedError" in function.__code__.co_names


def _close(value: object, expected: float, tolerance: float) -> bool:
    try:
        return abs(float(value) - expected) <= tolerance
    except (TypeError, ValueError):
        return False


def _numbers(value: object, count_: int) -> list[float] | None:
    try:
        numbers = [float(v) for v in value]  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None
    return numbers if len(numbers) == count_ else None


# ----------------------------------------------------------------------
# Checks of the four guided calculations
# ----------------------------------------------------------------------

def check_token_counts(n_patch_clip: object, patch_length_clip: object, w_p_shape_clip: object, rows_clip: object,
                       scores_clip: object, n_patch_generator: object, patch_length_generator: object,
                       scores_generator: object) -> None:
    """Check the counts of calculation 1, for 28 by 56 images, CLIP's patches of 7 and the generator's of 4."""
    expected = [
        ("n_patch_clip", n_patch_clip, 32, "the number of patches of 7 by 7 pixels in an image of 28 by 56 pixels"),
        ("patch_length_clip", patch_length_clip, 49, "the length P^2 C of the vector a_i of one patch of 7 by 7"),
        ("rows_clip", rows_clip, 33, "the rows of X in CLIP's image encoder: the patches and the class token"),
        ("scores_clip", scores_clip, 33 * 33, "the entries of the table of attention scores, one per pair of rows of X"),
        ("n_patch_generator", n_patch_generator, 98, "the number of patches of 4 by 4 pixels in the same image"),
        ("patch_length_generator", patch_length_generator, 16, "the length of the vector of one patch of 4 by 4"),
        ("scores_generator", scores_generator, 98 * 98,
         "the entries of the table of self-attention scores in the generator, which has no class token"),
    ]
    for name, given, target, meaning in expected:
        if not _close(given, target, 1e-9):
            raise AssertionError(f"{name} is {meaning}.")
    shape = _numbers(w_p_shape_clip, 2)
    if shape != [128.0, 49.0]:
        raise AssertionError("w_p_shape_clip is the shape (rows, columns) of W_p, which maps a patch vector of "
                             "length P^2 C to the width d_model = 128.")
    print("The counts of the tokens match.")


def check_clip_loss_by_hand(loss_image_0: object, loss_caption_0: object, lowest_with_two: object,
                            lowest_with_four: object) -> None:
    """Check calculation 2: the loss of image 0 and of caption 0 in the batch of three, and the floors."""
    S = [[5 * c for c in row] for row in ((0.8, 0.1, 0.3), (0.2, 0.6, 0.0), (0.4, 0.1, 0.7))]
    image = -S[0][0] + math.log(sum(math.exp(s) for s in S[0]))
    caption = -S[0][0] + math.log(sum(math.exp(S[m][0]) for m in range(3)))
    if not _close(loss_image_0, image, 1e-4):
        raise AssertionError("loss_image_0 is the cross-entropy of row 0 of S at its diagonal entry, with "
                             "S_mn = u_m . t_n / tau and 1 / tau = 5.")
    if not _close(loss_caption_0, caption, 1e-4):
        raise AssertionError("loss_caption_0 is the cross-entropy of column 0 of S at its diagonal entry.")
    if not _close(lowest_with_two, math.log(2), 1e-4):
        raise AssertionError("lowest_with_two is the smallest loss an image can have when its caption appears "
                             "twice in the batch, so that two columns of its row hold the same score.")
    if not _close(lowest_with_four, math.log(4), 1e-4):
        raise AssertionError("lowest_with_four is the same smallest loss when the caption appears four times.")
    print("The loss by hand and its floor match.")


def check_cross_attention_by_hand(scores: object, weights: object, h: object, x_new: object) -> None:
    """Check calculation 3: one query, two keys of words and one padding position, one head with d_k = 2."""
    s = 2 / math.sqrt(2)
    a = math.exp(s) / (math.exp(s) + 1)
    expected_h = (a * 1 + (1 - a) * 3, a * 2 + (1 - a) * 0)
    given = _numbers(scores, 2)
    if given is None or abs(given[0] - s) > 1e-4 or abs(given[1]) > 1e-4:
        raise AssertionError("scores are q . k / sqrt(d_k) for the two keys of words, in order.")
    given = _numbers(weights, 3)
    if given is None or any(abs(g - e) > 1e-4 for g, e in zip(given, (a, 1 - a, 0.0))):
        raise AssertionError("weights are the softmax of the scores over the two words, with the weight zero for "
                             "the padding position, three numbers in the order of the keys.")
    given = _numbers(h, 2)
    if given is None or any(abs(g - e) > 1e-4 for g, e in zip(given, expected_h)):
        raise AssertionError("h is the weighted average of the values, with the weights above; the output matrix "
                             "is the identity here.")
    given = _numbers(x_new, 2)
    if given is None or any(abs(g - (0.5 + e)) > 1e-4 for g, e in zip(given, expected_h)):
        raise AssertionError("x_new is the patch's vector after the layer: its old vector plus h.")
    print("The cross-attention by hand matches.")


def check_guidance_and_fid_by_hand(v_w1: object, v_w3: object, x_s: object, fid_1d: object) -> None:
    """Check calculation 4: the guided velocity at w = 1 and 3, one Euler step, and FID in one dimension."""
    if not _close(v_w1, 1.0, 1e-6):
        raise AssertionError("v_w1 is the guided velocity at w = 1, which is the velocity given the prompt alone.")
    if not _close(v_w3, -2 * 0.4 + 3 * 1.0, 1e-6):
        raise AssertionError("v_w3 is (1 - w) v(empty) + w v(prompt) at w = 3.")
    if not _close(x_s, 0.3 - 0.1 * 2.2, 1e-6):
        raise AssertionError("x_s is one Euler step with the guided velocity at w = 3 from the time 0.6 to 0.5, "
                             "moving against the velocity.")
    if not _close(fid_1d, 2.0 ** 2 + 2.5 ** 2, 1e-6):
        raise AssertionError("fid_1d is FID between the two one-dimensional sets: in one dimension the covariance "
                             "is the variance and its square root the standard deviation.")
    print("The guidance and FID by hand match.")


# ----------------------------------------------------------------------
# Tables and plots
# ----------------------------------------------------------------------

def print_table(title: str, columns: dict, digits: int = 3) -> None:
    """Print a table of numbers with one row per measure and one column per network or setting.

    columns maps the name of a column to its rows, a list of (label, value) pairs with the same labels in every
    column. A pair whose value is None is a heading over the rows that follow it. A value that is already a string
    is printed as it is."""
    names = list(columns)
    rows = columns[names[0]]
    label_width = max(len(label) for label, value in rows if value is not None) + 3
    widths = [max(len(name), digits + 6) + 3 for name in names]

    def shown(value, width):
        return f"{value:>{width}}" if isinstance(value, str) else f"{float(value):>{width}.{digits}f}"

    print(title)
    if any(names):
        print(" " * label_width + "".join(f"{name:>{width}}" for name, width in zip(names, widths)))
    for i, (label, value) in enumerate(rows):
        if value is None:
            print(label)
        else:
            print(f"{label:<{label_width}}" + "".join(shown(columns[name][i][1], width)
                                                      for name, width in zip(names, widths)))
    print()


TEAL = (0.0, 0.55, 0.55)


def _gray(axis, image):
    axis.imshow(image.detach().float().cpu().clamp(-1, 1), cmap="gray", vmin=-1, vmax=1)
    axis.set_xticks([])
    axis.set_yticks([])


def show_examples(images, titles, columns: int = 4) -> None:
    """Draw images of shape (N, 1, 28, 56) with a title over each."""
    import matplotlib.pyplot as plt

    rows = math.ceil(len(images) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 1.75 * rows), squeeze=False)
    for i, axis in enumerate(axes.flat):
        if i < len(images):
            _gray(axis, images[i, 0])
            axis.set_title(titles[i], fontsize=8)
        else:
            axis.axis("off")
    figure.tight_layout()
    plt.show()


def show_pair_table(held_out_ids: list[int]) -> None:
    """The 100 pairs as a table, left digit by row and right digit by column, the held-out ten and their swaps
    marked, under a printed explanation of how to read it."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from cs687 import caption

    dark, light, grey = "#d95f02", "#fde0c5", "#e8eef4"
    a, b = held_out_ids[0] // 10, held_out_ids[0] % 10
    print("How to read the table of the 100 pairs:")
    print(f"  Each cell is one pair. Its row is the digit on the left of the image, its column the digit on the right:")
    print(f"  the cell {a}{b} is \"{caption(a, b)}\", and the cell {b}{a} is \"{caption(b, a)}\".")
    print(f"  Dark cells:  the {len(held_out_ids)} pairs that never appear in training. Every row and every column holds one of them,")
    print("               so every digit is held out once on the left and once on the right.")
    print(f"  Light cells: the swaps of the dark cells, the same two digits on the other sides, such as {b}{a} for {a}{b}.")
    print("               They are trained on.")
    print("  Grey cells:  every other pair. They are trained on.")

    figure, axis = plt.subplots(figsize=(4.8, 5.7))
    for a in range(10):
        for b in range(10):
            held = a * 10 + b in held_out_ids
            swap_held = b * 10 + a in held_out_ids
            colour = dark if held else (light if swap_held else grey)
            axis.add_patch(plt.Rectangle((b, 9 - a), 0.94, 0.94, color=colour))
            axis.text(b + 0.47, 9 - a + 0.47, f"{a}{b}", ha="center", va="center", fontsize=7.5,
                      color="white" if held else "#333333")
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 10)
    axis.set_aspect("equal")
    axis.set_xticks([i + 0.47 for i in range(10)], range(10))
    axis.set_yticks([9 - i + 0.47 for i in range(10)], range(10))
    axis.set_xlabel("digit on the right (column)")
    axis.set_ylabel("digit on the left (row)")
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title("The 100 pairs: a cell is named by its left digit, then its right digit", fontsize=9)
    axis.legend(handles=[Patch(color=dark, label="never in training: the held-out pairs"),
                         Patch(color=light, label="swap of a held-out pair: trained on"),
                         Patch(color=grey, label="every other pair: trained on")],
                loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8, frameon=False)
    figure.tight_layout()
    plt.show()


def plot_clip_history(histories: dict, window: int = 50) -> None:
    """The loss, the accuracy inside the batch, and 1 / tau, for each run.

    A dotted line in each run's colour marks a value that depends on that run's batches alone, with c the number of
    copies of an image's caption in its batch: the mean of log c beside the loss, and the mean of 1 / c beside the
    accuracy."""
    import matplotlib.pyplot as plt

    def running(values):
        return [sum(values[max(0, i - window + 1):i + 1]) / (i - max(0, i - window + 1) + 1) for i in range(len(values))]

    def mean(values):
        return sum(values) / len(values)

    figure, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for label, h in histories.items():
        steps = range(1, len(h["loss"]) + 1)
        line, = axes[0].plot(steps, running(h["loss"]), label=label)
        colour = line.get_color()
        axes[1].plot(steps, running(h["batch_accuracy"]), color=colour, label=label)
        axes[2].plot(steps, h["inv_tau"], color=colour, label=label)
        axes[0].axhline(mean(h["log_copies"]), color=colour, linestyle=":",
                        label=f"{label}: mean of log c, {mean(h['log_copies']):.3f}")
        axes[1].axhline(mean(h["inverse_copies"]), color=colour, linestyle=":",
                        label=f"{label}: mean of 1/c, {mean(h['inverse_copies']):.3f}")
    for axis, title in zip(axes, ("loss (running mean)", "accuracy inside the batch (running mean)", "1 / tau")):
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("step")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    figure.tight_layout()
    plt.show()


def show_score_table(cosines, images, captions) -> None:
    """The table of the cosines u_m . t_n of a small batch, images by row and captions by column.

    Entry m of the batch is the image of row m with the caption of column m, and the cosine of the two is bold.
    Columns that hold the same sentence are drawn in one colour and named under the table."""
    import matplotlib.pyplot as plt

    n = len(captions)
    same: dict[str, list[int]] = {}             # a sentence that is in the batch more than once -> its columns
    for k, text in enumerate(captions):
        same.setdefault(text, []).append(k)
    same = {text: columns for text, columns in same.items() if len(columns) > 1}
    palette = ["#d95f02", "#00898c", "#7b3294"]
    colour_of = {k: palette[i % len(palette)] for i, columns in enumerate(same.values()) for k in columns}

    figure = plt.figure(figsize=(2.6 + 1.25 * n, 1.9 + 0.62 * n))
    grid = figure.add_gridspec(n, n + 1, width_ratios=[1.9] + [1] * n)
    values = cosines.detach().cpu()
    for m in range(n):
        axis = figure.add_subplot(grid[m, 0])
        _gray(axis, images[m, 0])
        axis.set_ylabel(f"image {m}", fontsize=8, rotation=0, ha="right", va="center")
        for k in range(n):
            axis = figure.add_subplot(grid[m, k + 1])
            v = float(values[m, k])
            axis.imshow([[v]], cmap="Blues", vmin=-0.2, vmax=1.0)
            axis.text(0, 0, f"{v:.2f}", ha="center", va="center", fontsize=9,
                      color="white" if v > 0.6 else "black", fontweight="bold" if m == k else "normal")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_edgecolor(colour_of.get(k, "black"))
                spine.set_linewidth(2.0 if k in colour_of else 0.8)
            if m == 0:
                axis.set_title(f"caption {k}\n{captions[k]}", fontsize=7, color=colour_of.get(k, "black"))
    notes = ["Row m is image m, column n is caption n, counted from 0 as in the notes, and a cell holds their cosine. "
             "Bold: an image with its own caption."]
    for columns in same.values():
        numbers = [str(k) for k in columns]
        notes.append(f"Captions {', '.join(numbers[:-1])} and {numbers[-1]} are the same sentence, so their columns are equal.")
    figure.supxlabel("\n".join(notes), fontsize=8.5)
    figure.tight_layout()
    plt.show()


def plot_loss(curve: list[float], window: int = 100) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 3.2))
    axis.plot(range(1, len(curve) + 1), curve, color="#9db4c0", linewidth=0.6, label="loss of each step")
    if len(curve) >= window:
        running = [sum(curve[i - window:i]) / window for i in range(window, len(curve) + 1)]
        axis.plot(range(window, len(curve) + 1), running, color="#1f3b73", label=f"mean of the last {window} steps")
    axis.set_xlabel("step")
    axis.set_ylabel("loss per pixel")
    axis.set_ylim(0, 0.6)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    plt.show()


def show_image_grid(rows: list[tuple[str, "torch.Tensor"]], title: str = "") -> None:
    """One row of images per entry (label, images of shape (k, 1, 28, 56))."""
    import matplotlib.pyplot as plt

    k = len(rows[0][1])
    figure, axes = plt.subplots(len(rows), k, figsize=(1.75 * k, 1.05 * len(rows) + 0.4), squeeze=False)
    for r, (label, images) in enumerate(rows):
        for c in range(k):
            _gray(axes[r][c], images[c, 0])
        axes[r][0].set_title(label, fontsize=8, loc="left")
    if title:
        figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    plt.show()


def plot_guidance_sweep(rows: list[dict], fid_floor: float) -> None:
    """Prompt accuracy and CLIPScore, the spread, and FID against the strength of guidance w."""
    import matplotlib.pyplot as plt

    ws = [r["w"] for r in rows]
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.3))
    axes[0].plot(ws, [r["prompt_accuracy"] for r in rows], marker="o", label="prompt accuracy")
    axes[0].plot(ws, [r["clipscore"] / 2.5 for r in rows], marker="s", label="CLIPScore / 2.5")
    axes[1].plot(ws, [r["spread"] for r in rows], marker="o", color="#7b6d8d")
    axes[2].plot(ws, [r["fid"] for r in rows], marker="o", color="#c8553d", label="generated against real")
    axes[2].axhline(fid_floor, color="#555555", linestyle=":", label="real against real, same numbers of images")
    for axis, title in zip(axes, ("agreement with the prompt", "spread among one prompt's images", "FID")):
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("strength of guidance w")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    axes[2].set_yscale("log")
    figure.tight_layout()
    plt.show()


def show_word_maps(image, shares, words: list[str], grid: tuple[int, int], title: str = "") -> None:
    """For each word, the image with each patch tinted teal by its share of weight on that word, each map on its
    own scale: the patch with the smallest share keeps its pixels, the one with the largest is the most teal."""
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F

    base = (image[0].detach().float().cpu().clamp(-1, 1) + 1) / 2
    rgb = base[..., None].repeat(1, 1, 3)
    teal = torch.tensor(TEAL)
    columns = 4
    rows = math.ceil(len(words) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.3 * columns, 1.85 * rows), squeeze=False)
    for i, axis in enumerate(axes.flat):
        axis.axis("off")
        if i >= len(words):
            continue
        share = shares[:, i].detach().float().cpu().reshape(grid)
        share = (share - share.min()) / (share.max() - share.min() + 1e-12)
        alpha = F.interpolate(share[None, None], size=tuple(base.shape), mode="nearest")[0, 0]
        tinted = rgb * (1 - 0.8 * alpha[..., None]) + teal * 0.8 * alpha[..., None]
        axis.imshow(tinted.clamp(0, 1))
        axis.set_title(f'"{words[i]}"  mean share {shares[:, i].mean():.2f}', fontsize=8)
    if title:
        figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Attaching the answers and running the public tests
# ----------------------------------------------------------------------

def _run_pytest(path: str, failure_message: str) -> None:
    import pytest

    for name in list(sys.modules):
        if name.startswith("test_"):
            del sys.modules[name]
    result = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", path])
    if result != pytest.ExitCode.OK:
        raise AssertionError(failure_message)


def _attach(module_name: str, function: Callable[..., object]) -> None:
    """Make the notebook's function the one the package and its loops use."""
    import importlib
    import cs687

    module = importlib.import_module(f"cs687.{module_name}")
    setattr(module, function.__name__, function)
    setattr(cs687, function.__name__, function)


_TASKS = {
    1: ("clip", "tests/test_image_tokens.py"),
    2: ("clip", "tests/test_clip_loss.py"),
    3: ("clip", "tests/test_zero_shot.py"),
    4: ("generator", "tests/test_cross_attention.py"),
    5: ("generator", "tests/test_guided_velocity.py"),
    6: ("measures", "tests/test_fid.py"),
}


def _run_task_tests(number: int, function: Callable[..., object]) -> None:
    if _is_incomplete(function):
        raise AssertionError(
            f"Task {number} is still incomplete. Replace the NotImplementedError in the answer-task-{number} cell, "
            f"run that cell again, and rerun this check."
        )
    module_name, path = _TASKS[number]
    _attach(module_name, function)
    _run_pytest(path, f"Task {number} has not passed all public tests. Review the failures above.")
    print(f"Task {number} passed all public tests.")


def run_task1_tests(image_tokens: Callable[..., object]) -> None:
    """Attach the Task 1 answer and run its public tests."""
    _run_task_tests(1, image_tokens)


def run_task2_tests(clip_loss: Callable[..., object]) -> None:
    """Attach the Task 2 answer and run its public tests."""
    _run_task_tests(2, clip_loss)


def run_task3_tests(zero_shot_probs: Callable[..., object]) -> None:
    """Attach the Task 3 answer and run its public tests."""
    _run_task_tests(3, zero_shot_probs)


def run_task4_tests(cross_attention: Callable[..., object]) -> None:
    """Attach the Task 4 answer and run its public tests."""
    _run_task_tests(4, cross_attention)


def run_task5_tests(guided_velocity: Callable[..., object]) -> None:
    """Attach the Task 5 answer and run its public tests."""
    _run_task_tests(5, guided_velocity)


def run_task6_tests(fid: Callable[..., object]) -> None:
    """Attach the Task 6 answer and run its public tests."""
    _run_task_tests(6, fid)


def run_all_public_tests(image_tokens, clip_loss, zero_shot_probs, cross_attention, guided_velocity, fid) -> None:
    """Attach all six answers and run the complete public test suite."""
    pairs = [("Task 1", image_tokens), ("Task 2", clip_loss), ("Task 3", zero_shot_probs),
             ("Task 4", cross_attention), ("Task 5", guided_velocity), ("Task 6", fid)]
    incomplete = [name for name, function in pairs if _is_incomplete(function)]
    if incomplete:
        raise AssertionError("Complete and rerun these answer cells first: " + ", ".join(incomplete))
    for number, (_, function) in enumerate(pairs, start=1):
        _attach(_TASKS[number][0], function)
    _run_pytest("tests", "One or more public tests failed. Review the failures above.")
    print("All 22 public tests passed.")
