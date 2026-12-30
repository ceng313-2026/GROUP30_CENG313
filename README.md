# GROUP30_CENG313 – Make Data Count: Finding Data References

**Group ID:** 30

CENG313 term project based on the Kaggle competition
[Make Data Count – Finding Data References](https://www.kaggle.com/competitions/make-data-count-finding-data-references).

**Current Kaggle score (late submission):**
* **Assignment 2 – proposed context classifier: public 0.517 · private 0.462**
* Assignment 1 – baseline B0: public 0.480 · private 0.319

Screenshots in [`submissions/`](submissions/).

## Team

| Name | Student ID | GitHub |
|------|-----------|--------|
| Ümmügülsüm Çiftçi | C21112022014 | [@ummugulsumciftci](https://github.com/ummugulsumciftci) |
| Ayça Yalçın | 23118080775 | [@Yalcinayca](https://github.com/Yalcinayca) |

## Competition and dataset

The goal is to find every reference to a research **dataset** in a scientific article and to classify it as

* **Primary** – data generated for this article, or
* **Secondary** – existing data reused by the article.

Datasets are cited either by **DOI** (e.g. `https://doi.org/10.5061/dryad.6m3n9`) or by an **accession ID**
(e.g. `GSE12345`, `PDB 1Y2T`, `E-MEXP-568`).

| File | Content |
|------|---------|
| `train/PDF/*.pdf` | 524 full-text training articles (one per `article_id`) |
| `train/XML/*.xml` | XML version for 400 of the training articles |
| `train_labels.csv` | `article_id, dataset_id, type` (`Primary` / `Secondary` / `Missing` = no counted dataset citation) |
| `test/PDF`, `test/XML` | articles to predict (the 30 visible test articles are also in the training set; the real test set is hidden) |
| `sample_submission.csv` | `row_id, article_id, dataset_id, type` |

**Metric:** F1 over unique `(article_id, dataset_id, type)` tuples – a prediction counts only if both the
identifier and its type are correct.

## Approach

### Assignment 1 – EDA and baseline (`assignment1_eda_baseline.ipynb`)
1. Text extraction from PDF (PyMuPDF, pypdf fallback) and XML, cleaning of identifiers broken by line breaks.
2. EDA: file inventory, label/type distribution, "Missing" rows, DOI vs accession, repositories, text length,
   recall ceiling, candidate noise, position of citations, discriminative context words.
3. Regex candidate extraction (DOIs + 18 accession families) with a ±250 character context window.
4. Baseline **B0 – regex + majority class**, evaluated with 5-fold GroupKFold by article: candidates are
   kept only if their DOI prefix / accession family was a dataset in the training folds, and each kept
   candidate gets the most frequent type of its kind (DOI or accession ID).

**Key EDA findings**
* 59 % of the labelled articles have no counted dataset; the 719 scored citations are 62 % Secondary, 38 % Primary,
  and the 10 largest articles contain 36 % of them.
* The identifier kind is the strongest signal: 66 % of DOIs are Primary, 86 % of accession IDs are Secondary.
* "Missing" rows still carry identifiers (figshare 10.6084, CCDC 10.5517) – being in a data repository is not enough.
* Only 2.9 % of the 20,416 regex candidates are real datasets; the candidates cover 82.6 % of the gold citations.
* Primary citations appear in data availability statements at the end of the paper, Secondary ones in
  methods/results.

**Baseline findings:** B0 learns DOI → Primary and accession → Secondary. Its main weakness is precision
(702 spurious predictions), because it ignores the context of a mention; 116 citations get the wrong type and
308 are missed (125 not found by the regexes, 183 removed by the repository filter).

### Assignment 2 – proposed solution (`assignment2_solution.ipynb`)
A two-stage pipeline that addresses the errors of B0:
1. **Better candidate extraction (recall):** DOIs with spaces inside are repaired (`src/data.py: repair_spaced_dois`)
   and five accession families missing in the EDA are added (GISAID EPI, PRIDE, Human Protein Atlas, BioModels,
   CATH; `src/utils.py: EXTRA_PATTERNS`). The recall ceiling rises from 0.826 to 0.930.
2. **Context classifier (precision + type):** a logistic regression (`src/models.py: ContextClassifier`) that labels
   every mention as None / Primary / Secondary from TF-IDF of its ±250-character context (identifier masked), the
   identifier kind / repository and hand-crafted mention features from the EDA (`src/data.py: add_mention_features`:
   reference-list position, data-availability cues, number of mentions, …). One decision per (article, identifier);
   the threshold is tuned on an inner split of the training articles.

The notebook compares the model with B0 using the same 5-fold GroupKFold and contains an ablation study, threshold
and error analysis, the most important features and the Kaggle late submission.

**Findings**
* The proposed model raises F1 from 0.322 to 0.337 in cross-validation and the **private leaderboard score from
  0.319 to 0.462**.
* It finds datasets much better than B0 (297 fewer spurious predictions, 20 fewer missed identifiers), but gives more
  identifiers the wrong type (169 vs. 116) because it predicts Primary too often.
* Ablation: text alone is weaker than B0 (0.254); combining the context with the identifier kind / repository is the
  decisive step (0.351); the hand-crafted features make the result more stable across folds.

## Results

5-fold GroupKFold cross-validation on the 523 labelled training articles.

| Model | Precision | Recall | F1 (CV) | F1 per fold (mean ± std) | Kaggle public | Kaggle private |
|-------|-----------|--------|---------|--------------------------|---------------|----------------|
| Oracle on A1 regex candidates (upper bound) | 1.000 | 0.826 | 0.905 | – | – | – |
| Oracle on A2 candidates (upper bound) | 1.000 | 0.930 | 0.964 | – | – | – |
| B0 regex + majority (Assignment 1) | 0.265 | 0.410 | 0.322 | 0.321 ± 0.087 | 0.480 | 0.319 |
| B0 + better candidates (ablation) | 0.258 | 0.419 | 0.319 | 0.318 ± 0.086 | – | – |
| Context: text only (ablation) | 0.213 | 0.316 | 0.254 | 0.257 ± 0.026 | – | – |
| Context: text + kind/repository (ablation) | 0.313 | 0.399 | 0.351 | 0.343 ± 0.135 | – | – |
| **Context classifier – proposed (Assignment 2)** | 0.313 | 0.364 | **0.337** | 0.337 ± 0.090 | **0.517** | **0.462** |

The private leaderboard score of B0 (0.319) is almost identical to its cross-validation F1 (0.322), which shows that
article-level GroupKFold is a reliable estimate of the performance on unseen articles. The public score (0.480) is
computed on a smaller part of the hidden test set and is therefore noisier. For the proposed model the leaderboard
gain (+0.143 private) is much larger than the cross-validation gain (+0.015); possible reasons are discussed in
Section 8 of `assignment2_solution.ipynb`. The screenshots of the submissions are in [`submissions/`](submissions/).

## Repository structure

```
GROUP30_CENG313/
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb
├── assignment2_solution.ipynb
├── src/
│   ├── __init__.py   empty, makes src importable
│   ├── data.py       paths, label loading, PDF/XML text extraction, cleaning, DOI repair, mention features
│   ├── models.py     baseline B0, context classifier, oracle, GroupKFold cross-validation
│   └── utils.py      identifier regexes, normalisation, candidates, F1 metric, submission, plotting
├── data/             NOT committed (downloaded with the Kaggle API, excluded in .gitignore)
└── submissions/      Kaggle score screenshots (baseline_result.png, assignment2_context_classifier.png)
```

## Data download

The data is not part of this repository. Join the competition on Kaggle and accept its rules, create an API key
(*Kaggle → Settings → API → Create Legacy API Key*, which downloads `kaggle.json`), then run:

```bash
kaggle competitions download -c make-data-count-finding-data-references -p data
unzip data/make-data-count-finding-data-references.zip -d data
```

In Colab, the second cell of the notebook does this automatically: it asks for `kaggle.json` and unpacks the data to
`/content/data`.

## How to run

**Google Colab** – open [`assignment1_eda_baseline.ipynb`](https://colab.research.google.com/github/ceng313-2026/GROUP30_CENG313/blob/main/assignment1_eda_baseline.ipynb)
or [`assignment2_solution.ipynb`](https://colab.research.google.com/github/ceng313-2026/GROUP30_CENG313/blob/main/assignment2_solution.ipynb) in Colab
1. Open the notebook in Colab (links above, or *File → Open notebook → GitHub*).
2. Set `GITHUB_USER` and `REPO_DIR` in the first cell and run it (clones the repo, installs PyMuPDF). For a private repo, add a `GITHUB_TOKEN` secret in Colab first.
3. Accept the competition rules on Kaggle, create `kaggle.json` (*Kaggle → Settings → API → Create Legacy API Key*) and upload it when the second cell asks.
4. *Runtime → Run all*. Assignment 1 takes a few minutes (text extraction ≈ 1–2 min, cached in `/content/`);
   Assignment 2 takes about 20–25 minutes, because the context classifier is trained in 5 folds for several
   ablation variants.

**Local**
```bash
git clone https://github.com/ceng313-2026/GROUP30_CENG313.git && cd GROUP30_CENG313
pip install -r requirements.txt
# download the data into data/ as described in "Data download"
jupyter notebook assignment1_eda_baseline.ipynb
```

**Kaggle (submission):** this is a code competition, so predictions must be produced by a Kaggle notebook with
internet disabled. Upload the `src/` folder as a private Kaggle Dataset and attach it, together with the competition
data, to a new notebook. The notebook copies `src/` to `/kaggle/working/src`, trains the model (B0 for Assignment 1,
`ContextClassifier` with `repair_dois=True` and `extra_patterns=True` for Assignment 2) on all training articles,
predicts the test articles and writes `/kaggle/working/submission.csv`; then *Save Version → Save & Run All* and
submit that version. PyMuPDF is not available offline on Kaggle, so PDF text is extracted with pypdf there
(slower – about 25 min for the training articles – and slightly different text than in Colab).

## Progress log

| Date | Member | Work |
|------|--------|------|
| 04-11-2026 | Ümmügülsüm Çiftçi | Repository created; README, .gitignore, requirements, `src/utils.py` and `src/data.py` added |
| 05-11-2026 | Ümmügülsüm Çiftçi | EDA: file inventory, labels, identifiers, text extraction |
| 06-11-2026 | Ümmügülsüm Çiftçi | EDA: extended accession regexes, candidates, positions, context words |
| 08-11-2026 | Ayça Yalçın | Baseline B0 (regex + majority) in `src/models.py`, 5-fold GroupKFold CV, error analysis, submission file |
| 08-11-2026 | Ümmügülsüm Çiftçi | EDA interpretations, summary and README results |
| 08-11-2026 | Ümmügülsüm Çiftçi | PDF extraction made robust to broken pages (pypdf on Kaggle); Kaggle notebook and first submission (B0) |
| 09-11-2026 | Ümmügülsüm Çiftçi | Kaggle results added to README (public 0.480, private 0.319) |
| 13-11-2026 | Ümmügülsüm Çiftçi | Notebook restructured into the 7 required sections: problem definition, data overview, preprocessing, interpretation of every plot, conclusion |
| 02-12-2026 | Ümmügülsüm Çiftçi | Assignment 2, Stage 1: new accession families and plotting helper in `src/utils.py`; spaced-DOI repair and mention features in `src/data.py` |
| 04-12-2026 | Ümmügülsüm Çiftçi | Assignment 2 notebook started: goal, setup, recall ceiling of the improved candidates |
| 06-12-2026 | Ümmügülsüm Çiftçi | Assignment 2 notebook: mention features of Stage 2 compared by class |
| 09-12-2026 | Ümmügülsüm Çiftçi | Assignment 2 notebook: context classifier and first comparison with B0 |
| 13-12-2026 | Ayça Yalçın | Context classifier (`ContextClassifier`) added to `src/models.py` |
| 17-12-2026 | Ayça Yalçın | Added error breakdown analysis cell for proposed context classifier in `assignment2_solution.ipynb` |
| 21-12-2026 | Ayça Yalçın | Added sample FP/FN inspection cell for proposed context classifier in `assignment2_solution.ipynb` |
| 21-12-2026 | Ayça Yalçın | Added predicted type distribution check cell in `assignment2_solution.ipynb` |
| 22-12-2026 | Ayça Yalçın | Added gold vs. predicted type distribution comparison cell in `assignment2_solution.ipynb` |
| 25-12-2026 | Ayça Yalçın | Added TP/FP/FN breakdown bar chart for proposed context classifier in `assignment2_solution.ipynb` |
| 25-12-2026 | Ayça Yalçın | Added error ratio summary cell for proposed context classifier in `assignment2_solution.ipynb` |
| 26-12-2026 | Ayça Yalçın | Added FP/FN error balance summary cell for proposed context classifier in `assignment2_solution.ipynb` |
| 27-12-2026 | Ayça Yalçın | Added concise error-balance takeaway cell for proposed context classifier in `assignment2_solution.ipynb` |
| 29-12-2026 | Ayça Yalçın | Added error-analysis sanity check cell for proposed context classifier in `assignment2_solution.ipynb` |
| 30-12-2026 | Ümmügülsüm Çiftçi | Assignment 2 notebook finalised: section structure, ablation study, threshold analysis, comparison with B0, top features, conclusion; FP/FN inspection cell fixed |
| 30-12-2026 | Ümmügülsüm Çiftçi | Kaggle late submission of the context classifier (public 0.517, private 0.462); notebook interpretations filled with the final results and Kaggle scores; screenshot `submissions/assignment2_context_classifier.png` added; README updated for Assignment 2 |

## Kaggle submission history

| Date | Notebook version | Model | Public LB | Private LB |
|------|------------------|-------|-----------|------------|
| 08-11-2026 | Version 2 ([notebook](https://www.kaggle.com/code/mmglsmifti/group30-ceng313)) | B0 regex + majority | 0.47957 | 0.31936 |
| 30-12-2026 | Version 3 "Assignment 2 - context classifier" ([notebook](https://www.kaggle.com/code/mmglsmifti/group30-ceng313)) | Context classifier (Assignment 2) | 0.51707 | 0.46247 |

Late submissions (after the competition deadline) from Ümmügülsüm Çiftçi's Kaggle account (mmglsmifti). Version 1
was rejected because internet was enabled in the notebook.
