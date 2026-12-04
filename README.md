# smolvla-action-expert-compression

**Is the action expert low-rank?** Bytes-matched compression of a flow-matching VLA under closed-loop evaluation.

Final project for NYU Efficient AI (Fall 2026). At equal stored bytes, does low-rank (SVD) or low-bit
(quantization) compression of SmolVLA's action expert keep more closed-loop LIBERO success, and does the
storage saved turn into measured speed?

**Status (Nov 10, 2026):** design frozen, repository set up, no model runs yet.

| Read | For |
| --- | --- |
| [`docs/course-design.md`](docs/course-design.md) | The design: questions, arms, statistics, schedule |
| [`docs/HANDOFF.md`](docs/HANDOFF.md) | Where things stand and what is next |
| [`docs/research-record.md`](docs/research-record.md) | Claim ledger, derivations, correction log, references |
| [`env/pins.md`](env/pins.md) | Pinned versions and HPC setup |
| [`results/LOG.md`](results/LOG.md) | What has been run |

```bash
pip install -e ".[dev]" && pre-commit install
pytest
```

## Local setup (laptop)

Use a project-local virtual environment so that `pip` and `python` are the same interpreter
(Python 3.12 or newer, see [`env/pins.md`](env/pins.md)).

```bash
# One-time setup, from the repository root
conda deactivate                      # only if a conda env such as (base) is active
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"     # "python -m pip" so pip matches python
pre-commit install                    # ruff + CPU tests run before every commit
python -m pytest                      # CPU tests; GPU tests are deselected

# Every new terminal
source .venv/bin/activate             # the prompt shows (.venv)
```

- In VS Code, select `.venv` as the interpreter (Command Palette → "Python: Select Interpreter").
- Use `python -m pytest`, not bare `pytest`, which may run under another Python and fail with
  `No module named aec`.
- If conda is active, its Python may shadow the venv; deactivate it first.
- Never commit `.venv/` (it is in `.gitignore`).

Model: [`HuggingFaceVLA/smolvla_libero`](https://huggingface.co/HuggingFaceVLA/smolvla_libero).
Code base: [LeRobot](https://github.com/huggingface/lerobot) at a pinned commit.
