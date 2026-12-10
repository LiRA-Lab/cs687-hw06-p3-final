# CS 687 · Homework 6 · Project 3, final checkpoint

This is a standalone student repository for Homework 6. It follows Lecture 6. From part a's notes it uses the
sections "An image as a sequence of tokens", "A transformer that reads a whole image" and "Connecting images to
language", without the subsection on the sigmoid loss. From part b's notes it uses "Judging generated images",
"Generation from a text", the subsections "Patches of the compressed image as tokens", "The time and the class label
in every transformer block" and "A transformer steered by a prompt", and the subsection "The vectors of the prompt
from three text encoders".

Both parts use one dataset: images of two handwritten digits side by side, with captions such as "a three on the
left and a seven on the right". In part a you cut an image into tokens, write CLIP's loss, train a small CLIP from
scratch, classify images with sentences as the classes, including ten pairs of digits that never appear in
training, and train a second CLIP whose batches never hold a pair together with its swap. In part b you write FID,
write the cross-attention layer through which a diffusion transformer reads every vector of your CLIP's text
encoder, train that generator, write the velocity of classifier-free guidance, measure how the strength of guidance
trades variety for agreement with the prompt, and draw where in the image each word of the prompt is read.

Project 3 is this one homework. It uses no code of the earlier projects. Flow matching and the Euler sampler of
Lecture 5, which Homework 5 assessed, are supplied complete.

A GPU runtime is needed. On a Colab T4, each of the two CLIP trainings takes about 2 minutes, the generator's
training about 16 minutes, and the sampling of sections 9 and 10 about 4 minutes; a run of the whole notebook takes
about 23 minutes.

## What you must complete

The Colab notebook contains fourteen assessed answer cells:

- four short guided-calculation cells;
- six programming-task cells; and
- four Markdown report-response cells.

The programming tasks are:

| task | tagged notebook cell | function |
|---|---|---|
| Task 1 | `answer-task-1` | `image_tokens` |
| Task 2 | `answer-task-2` | `clip_loss` |
| Task 3 | `answer-task-3` | `zero_shot_probs` |
| Task 4 | `answer-task-4` | `cross_attention` |
| Task 5 | `answer-task-5` | `guided_velocity` |
| Task 6 | `answer-task-6` | `fid` |

All ten code-answer cells contain `NotImplementedError` placeholders. The surrounding code is supplied complete: the
data and the captions, the transformer blocks, the two encoders of CLIP, whose image encoder calls your Task 1,
CLIP's training loop, which calls your Task 2, the generator with adaLN-Zero, which cuts its patches with your Task 1
and whose every block calls your Task 4, its training loop by flow matching, the Euler sampler, which calls your
Task 5, the measures, which call your Task 6, and the plots. The four report cells contain written response
placeholders. Your completed notebook is the authoritative submission;
you do not need to copy its implementations into `.py` files.

## Grading

Homework 6 is graded out of 100 points:

| assessed work | points |
|---|---:|
| Four guided calculations | 16 |
| Task 1: the tokens of an image | 4 |
| Task 2: CLIP's loss | 6 |
| Task 3: zero-shot classification | 3 |
| Task 4: cross-attention | 6 |
| Task 5: the guided velocity | 3 |
| Task 6: FID | 2 |
| Four written responses | 60 |
| **Total** | **100** |

All ten code exercises are graded all-or-nothing. Each guided calculation receives either 4 points or 0 points.
Each task receives its points only if it passes every staff-controlled test of that task. Partially correct code
does not receive partial credit. The written responses are graded separately.

The runs themselves are not graded. Their outputs, the training curves, the zero-shot results, the comparison of
the two CLIPs, the measures on real images, the samples, the sweep over the strength of guidance, the maps of the
words and the two shipped generators, are the evidence your written responses are read against, so save the
notebook with its outputs. Grading runs your notebook again from a clean environment, to check the calculations and
the six tasks, with short trainings in place of yours.

## Google Colab

The notebook, `homework06_colab.ipynb`, is attached to the Moodle assignment for Homework 6. Download it from there
and upload it to Google Colab. Work in that uploaded notebook and save it there; do not create a new notebook and
paste the cells into it, because a new notebook loses the cell identifiers and metadata that grading depends on.
Choose a GPU runtime under Runtime > Change runtime type before you start, because changing the runtime later
restarts the notebook. Run the notebook from top to bottom. Its setup cell clones this repository and installs the
required Python packages. After setup the notebook needs no network access.

The notebook lets you develop all six implementations interactively. A focused check follows each code-answer cell
so that you receive feedback before continuing. Near the end, a final cell runs all four calculation checks and all
22 public tests together. Run these cells inside the notebook: a separate `pytest` process cannot see definitions
that exist only in the notebook kernel.

The three trainings save their networks in `runs/clip.pt`, `runs/clip_order_blind.pt` and `runs/generator.pt`, and
running a training cell again restores its network in seconds instead of training again, as long as the session's
disk is still there. Delete the file to train again from scratch, for example after changing Task 1, 2 or 4. Every
run is seeded, so a rerun on the same machine prints nearly the same values; a GPU's arithmetic is not exactly
repeatable, so the last digits can differ.

You may work on your own computer instead if you can set up the required Python and Jupyter environment yourself.

## Homework workflow

1. Read the sections of the Lecture 6 notes named at the top of this file.
2. Work through the notebook in order. Complete the four guided-calculation cells and the six programming-task
   cells, and run each immediate check.
3. Restart the runtime and run the complete notebook from top to bottom.
4. Confirm that the final check reports that all four guided calculations and all 22 public tests passed.
5. Complete the four questions in the notebook's report section, using evidence from your own runs. If a run
   trained again before you submit, check that every value and phrase your report quotes matches the new outputs.

Do not modify the tests to make an implementation pass. The tests describe the required behavior and grading uses a
staff-controlled copy. Write the six functions yourself: the point of the homework is to see what is inside CLIP and
the generator.

## Protect the notebook structure

Automatic grading depends on the released notebook structure. Follow these rules while working:

- In a code-answer cell, edit only between `YOUR CODE STARTS HERE` and `YOUR CODE ENDS HERE`, and keep both marker
  lines.
- In a written-answer cell, replace only the placeholder below `**Response:**`. Do not remove the response marker.
- Do not delete, duplicate, or reorder supplied cells. You may add separate scratch cells for your own experiments.
  Grading removes every cell that is not part of the released notebook before it runs your notebook, so a scratch
  cell never counts: each answer must work on its own inside its answer region, with every helper and import it
  needs written there.
- Do not convert a supplied code cell to Markdown or a supplied Markdown cell to code.
- Do not change notebook metadata, cell tags, stable cell IDs, the assignment identifier, or the assignment-version
  number.
- Do not edit supplied instructions, demonstrations, setup code, checks, or code outside marked answer regions.
- Keep the outputs of sections 2 to 10 in the saved notebook, and leave Colab's setting "Omit code cell output when
  saving this notebook" off.

Execution counts do not matter, because grading runs your notebook again from a fresh kernel.

If you accidentally change the structure, obtain a fresh copy of the released notebook and copy only your answers
into its designated answer regions. A submission whose structure has changed is set aside for manual inspection and
loses 20 points, because staff have to repair the file by hand before it can be graded. An answer that cannot be
identified reliably receives zero for that component.

## Deliverables

- the completed Homework 6 notebook, with its outputs

The completed notebook is the single Homework 6 submission. Save the notebook in Colab, rename it to
`homework06_colab_STUDENTNUMBER.ipynb`, replacing `STUDENTNUMBER` with your student number, for example
`homework06_colab_22206543.ipynb`, and download it with File > Download > Download .ipynb. Upload that exact file,
and only that file, to the Moodle assignment for Homework 6. Moodle's account record, rather than the filename
alone, remains the authoritative student identity. The required filename format is nevertheless mandatory, and a
submission whose file name does not follow it loses 10 points.

A late submission loses 10 points for every hour past the submission time, and a started hour counts as a whole
hour, so a submission ten hours late receives zero. Moodle's record of the upload time is what counts.

You may submit unanswered work; an unanswered cell receives zero for that component. An unreadable file or a file
that is not an `.ipynb` notebook cannot be graded and receives a grade of zero.

## Repository layout

```text
README.md            this file
requirements.txt     the Python packages the notebook installs
pytest.ini           the test configuration the notebook's checks use
notebook_support.py  supplied setup, calculation checks, plotting and public-test helpers
cs687/               the course package: the data and captions, the transformer blocks, CLIP, the generator,
                     the measures, and the six Homework 6 tasks left for you
tests/               inspectable public tests run by the notebook, one file per task
data/                the 60,000 training images of the MNIST database of handwritten digits and their labels,
                     in their original files
weights/             the course's order-blind CLIP and the two generators trained on its text encoder, for section 10
notebooks/           the Colab entry point and authoritative code submission
```
