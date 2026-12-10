# TorchCode practice

Worked exercises from [duoan/TorchCode](https://github.com/duoan/TorchCode), rewritten as plain Python files instead of Jupyter notebooks. Each folder holds one task:

- `TASK.md` describes the task and lists the PyTorch functions it needs, with their syntax and a link to the official docs.
- `CONCEPT.md` explains the idea behind the task: what it is, why it is used, and where it shows up in real models.
- `<task>.py` holds the implementation.
- `test_<task>.py` holds the same checks the TorchCode judge runs, ported to pytest.

To try a task yourself, empty the function body in `<task>.py` (or start from the template in `TASK.md`) and run the tests.

## Setup

```bash
uv sync
```

## Running the tests

One task:

```bash
uv run pytest 01_relu
```

All tasks:

```bash
uv run pytest
```

Each implementation file can also be run directly for a quick look at its output:

```bash
uv run python 01_relu/relu.py
```

## Progress

| # | Task | Difficulty | Solved |
|---|------|------------|--------|
| 01 | [ReLU](01_relu/TASK.md) | Easy | yes |
| 02 | [Softmax](02_softmax/TASK.md) | Easy | yes |
| 16 | [Cross-entropy loss](16_cross_entropy/TASK.md) | Easy | yes |
| 17 | [Dropout](17_dropout/TASK.md) | Easy | yes |
| 18 | [Embedding layer](18_embedding/TASK.md) | Easy | yes |
| 19 | [GELU activation](19_gelu/TASK.md) | Easy | no |
| 20 | [Kaiming initialization](20_weight_init/TASK.md) | Easy | no |
| 21 | [Gradient norm clipping](21_gradient_clipping/TASK.md) | Easy | no |
| 31 | [Gradient accumulation](31_gradient_accumulation/TASK.md) | Easy | no |

Folder numbers follow the original repository, so the gaps are the Medium and Hard tasks that are not added yet.
