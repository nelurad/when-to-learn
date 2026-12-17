# When to learn

Code, saved runs and manuscript source for:

> Radpour, N. D. *When to learn: the timing of updates trades adaptation against retention under a fixed budget.* Manuscript submitted to Royal Society Open Science.

The question is simple: if a learner can make only a fixed number of weight updates, does it matter *when* it makes them? A contraction model of learning gives the best schedule in closed form: a burst after abrupt change, evenly spaced updates under gradual drift, and a burst followed by a steady floor when both occur. These predictions are tested on Split CIFAR-10 and CIFAR-100 and on four years of HuffPost news headlines. A controller built from the optimal schedule's form is also tested; it sees only its own loss.

Every number, table and figure in the paper is computed by code from the saved runs in `results/`.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Experiments, tuning, statistics, and the scripts that write the paper's numbers and tables |
| `data/` | Scripts that download the datasets and build the frozen features the experiments use |
| `results/` | Every saved run (one JSON line per run), the tuned settings, and the statistics tables |
| `paper/` | LaTeX source, figures and compiled PDF of the manuscript |
| `analysis_notebook.ipynb` | The complete record of every cell run for this project, in order, with outputs |

### Code

| File | What it does |
|---|---|
| `when_cifar.py` | CIFAR experiments: the stream, the learners (frozen ResNet-18 features with a trainable head; a small CNN from scratch), the content rules (ER, DER++) and every update schedule |
| `when_news.py` | The same learner and schedules on HuffPost headlines in date order |
| `theory_ctrl.py` | The controller whose burst size comes from Proposition 3 |
| `tune.py`, `tune_cnn.py` | Tuning on validation seeds 100–102 |
| `run_grid.py`, `run_v3.py` | CIFAR test grids on seeds 0–9 (`run_v3.py` also records accuracy on new and earlier classes) |
| `run_news.py` | News tuning (2012–2013) and testing (2014–2017) |
| `run_overnight.py` | Oracle-split robustness sweep (part A) and the Proposition-3 controller's tuning and testing (parts Btune, Btest, newstune, newstest) |
| `embed_news.py` | Sentence embeddings of the headlines (all-MiniLM-L6-v2); `--check N` re-encodes N rows and compares them with the cache |
| `analyze.py`, `analyze_news.py`, `analyze_overnight.py` | Paired t-tests across seeds against even spacing, Holm-corrected |
| `news_extras.py` | Drift diagnostics for the news stream |
| `detection_lag.py` | When the controller detected each task switch |
| `make_paper_numbers.py`, `make_overnight_numbers.py` | Write the numbers and tables in `paper/` (`results_*.tex`, `tab_*.tex`) |

## Data

Both datasets are public and are fetched from Hugging Face:

- **CIFAR-10 and CIFAR-100** (`uoft-cs/cifar10`, `uoft-cs/cifar100`). `data/make_cifar_features.py` downloads them and extracts frozen ResNet-18 features (timm `resnet18.a1_in1k`, ImageNet-pretrained, inputs resized to 96 px).
- **News Category Dataset** (Misra, 2022; `heegyu/news-category-dataset`). `data/download_news.py` downloads it, and `code/embed_news.py` builds the embeddings.

Downloaded data and features go to `./.cache/` (or to `$CS_WORKDIR/.cache/` if that variable is set). They are not stored in this repository.

## Reproducing the results

The scripts expect the code, the saved runs and the paper to sit together in one folder named `icml/`, and they are run from the folder above it. To set that up:

```bash
mkdir icml
cp code/*.py results/* icml/
cp -r paper icml/paper
python data/make_cifar_features.py
python data/download_news.py
python icml/embed_news.py
```

Everything runs on CPU. The experiments were run in this order; the exact calls, with their outputs, are in `analysis_notebook.ipynb`:

1. **CIFAR tuning:** `tune.main(["cifar10"], (0.02, 0.05, 0.10), ("er", "derpp"), out="icml/tune_runs_cifar10.json")`, then copy `icml/tuned.json` to `icml/tuned_cifar10.json`. Do the same for `cifar100`. Run `tune_cnn.main()` for the CNN.
2. **CIFAR test runs:** `run_grid.main("cifar10", "feat", "v2")`, `run_grid.main("cifar100", "feat", "v2")`, `run_grid.main("cifar10", "cnn", "v2", seeds=tuple(range(6)))`, and `run_v3.main(name)` for each dataset.
3. **News:** `run_news.main()`, then `analyze_news.main()` and `news_extras.main()`.
4. **Overnight additions:** `python icml/run_overnight.py A Btune newstune Btest newstest`, then `python icml/analyze_overnight.py`, `python icml/make_overnight_numbers.py` and `python icml/detection_lag.py`.
5. **Paper numbers:** `python icml/make_paper_numbers.py`.

Each run script appends one line per finished run to its `.jsonl` file, so an interrupted run picks up where it stopped. Because the saved runs are included, you can go straight to the statistics and number-writing steps without re-running any experiment.

### Figures

Figures 2, 4 and 5 were drawn in notebook cells from the saved runs, and Figure 3 from the model's closed-form optimal schedules. In `analysis_notebook.ipynb`, these are the cells titled "Redraw Figure 2 with the off-scale RCCDA point marked", "Draw the theory figure from the closed-form optimal schedules", "Redraw the trade-off figure without the off-scale points" and "Redraw the news figure with layout fixes". Those cells use variables set by earlier cells. Figure 1 is a schematic illustration and shows no data.

## Software

Python 3.13 with numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, torch 2.15.0, timm 1.0.32, transformers 5.27.1, huggingface_hub 2.7.0, matplotlib 3.11.2 and pyarrow 26.0.1 (see `requirements.txt`).

## Contact

Nelu D. Radpour, Department of Psychology, Florida State University · radpour@psy.fsu.edu · ORCID [0009-0009-0760-9955](https://orcid.org/0009-0009-0760-9955)
