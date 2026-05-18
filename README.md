# Tianchi used-car price prediction

Tabular regression (MAE): feature engineering in `fe.py`, many `train_*.py` base models, `stack.py` for SLSQP + residual LightGBM stacking. See `REPORT.html` and `key_learning.html` for the full write-up.

## Data

Place the competition CSVs in the repo root (names are hard-coded in `fe.py`):

- `used_car_train_20200313.csv`
- `used_car_testB_20200421.csv`

**Redistribution:** check the competition / dataset license before publishing these files on a public GitHub repo. If you must omit them, leave the filenames documented here and add those lines to `.gitignore`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

First run builds `.cache/features.pkl` (~large on disk; gitignored).

## Typical workflow

1. Train base models (each writes `.ckpt_v3/<name>.npz` — gitignored).
2. `python3 stack.py` → writes `submission_v3.csv`.

Pseudo-label flows use `make_pseudo*.py` as documented in `REPORT.html`.

## Key files

| File | Role |
|------|------|
| `fe.py` | Features + paths + checkpoint dir |
| `stack.py` | Load OOF/test `.npz`, stack, export submission |
| `train_*.py` | Per-model training scripts |
| `make_pseudo*.py` | Pseudo-label generation |

## License

Add your own `LICENSE` if the repo is public. Competition data and `requirement.docx` remain subject to their original terms.
