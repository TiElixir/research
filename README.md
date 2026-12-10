# Confident in Any Script?

Code, data and results for the paper *Confident in Any Script? Calibration of Instruction-Tuned LLMs on Hindi, Romanized Hindi, and Hinglish Multiple-Choice Questions* (Yashvardhan Rai and Divyanshi Bhatia, IIEST Shibpur).

Five Qwen2.5-Instruct models (0.5B to 14B) answer 600 MMLU questions in English, Hindi (Devanagari), romanized Hindi and Hinglish. We measure accuracy, calibration (ECE, Brier, NLL) and discrimination (AUROC, risk-coverage). Confidence is the renormalized probability of the chosen option letter.

## Layout

| Path | Content |
|---|---|
| `data/complete_questions.json` | The 600 questions in all four forms (see `data/README.md`) |
| `configs/experiment_translated_system.yaml` | Main run: whole prompt, system message included, in each condition's language |
| `configs/experiment_english_system.yaml` | Comparison run: English system message for every language |
| `configs/models.yaml` | Model IDs, precision and NF4 settings |
| `src/calibration/` | Prompting, scoring, metrics and the run CLI |
| `scripts/` | Model download, environment checks, spreadsheet export |
| `results/predictions/bd0b7f5fd66a.csv` | Main run, 12,000 predictions |
| `results/predictions/42aa9c622904.csv` | Comparison run, 12,000 predictions |
| `results/compiled_predictions_600_*.xlsx` | The same predictions as spreadsheets |
| `paper/` | LaTeX source, figures, tables and the analysis scripts that produce them |
| `tests/` | Unit tests |

## Setup

Python 3.10 or newer, and a CUDA build of PyTorch that supports your GPU.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[inference,nf4,test,excel]"
pytest
```

The paper's runs used Transformers 5.20.2, PyTorch 2.14.1 (CUDA 13.2) and one RTX 5070 (12 GB). The 7B and 14B models are loaded in 4-bit NF4 through bitsandbytes.

## Reproducing the runs

Download the models into `models/`:

```bash
python -m calibration download-model --model qwen-0.5b
# repeat for qwen-1.5b, qwen-3b, qwen-7b-nf4, qwen-14b-nf4
```

Run both experiments. Models load one at a time, and finished rows are skipped if a run is restarted.

```bash
python -m calibration run --config configs/experiment_translated_system.yaml --limit 600
python -m calibration run --config configs/experiment_english_system.yaml --limit 600
```

The experiment ID is a hash of the config, so these write to `results/predictions/bd0b7f5fd66a.csv` and `results/predictions/42aa9c622904.csv`.

## Reproducing the paper's numbers

The analysis needs pandas, numpy, scipy, scikit-learn and matplotlib. From `paper/`:

```bash
python all.py ../results/predictions/bd0b7f5fd66a.csv     # metrics, bootstrap CIs, figures
python gen_tables.py                                      # LaTeX tables t_*.tex
python compare_system.py ../results/predictions/bd0b7f5fd66a.csv ../results/predictions/42aa9c622904.csv
python check_paper_numbers.py ../results/predictions/bd0b7f5fd66a.csv   # checks every number quoted in paper.tex
pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

`tpl_hindi.tex` and `ex_hindi.tex` (the Devanagari figures) compile with XeLaTeX and need a Devanagari font such as Nirmala UI.

## License and data

MMLU is released under the MIT license. The Hindi translations are unreviewed `googletrans` output; the romanized Hindi and Hinglish versions were generated with Gemini 3.1 Pro and checked by one of the authors.
