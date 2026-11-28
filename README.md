# Transformer-Based Detection of Depression Signals in Social Media Text

Code for the undergraduate thesis *"Transformer-Based Detection of Depression Signals in Social Media Text: A Comparative Study of Deep Learning Models"* (BSc in Software Engineering, Metropolitan University, Sylhet, Bangladesh).

The thesis compares TF-IDF baselines with fine-tuned Transformer models on one binary task, depression-related versus non-depression-related text, in English and in Bangla.

> **This is a research project, not a diagnostic or screening tool.** The labels come from public datasets and are not clinical diagnoses. The models detect patterns tied to each dataset's labels. Do not use them to assess, screen or target real people.

## Contents

| Notebook | What it does |
|---|---|
| `01_data_preparation.ipynb` | Loads the two public datasets, cleans the text, removes exact and near duplicates and conflicting labels, creates the splits, and writes dataset cards. |
| `02_baselines_and_english_transformers.ipynb` | TF-IDF with LinearSVM and logistic regression; fine-tunes DistilBERT, BERT-base and RoBERTa-base (seeds 42, 43, 44); metrics, bootstrap intervals, exact McNemar tests, efficiency measurements. |
| `03_bangla_cv_and_error_analysis.ipynb` | Stratified 5-fold cross-validation for BanglaBERT (with its normaliser) and XLM-RoBERTa, with and without a class-weighted loss, and TF-IDF under the same folds; error analysis; trade-off figure. |

The notebooks were run on the free Google Colab tier with a T4 GPU, and they save outputs to a `thesis/` folder on Google Drive.

## Data (not included)

No dataset files and no post text are included in this repository. Download the data from the original sources and follow their terms:

- **English:** Hugging Face `hugginglearners/reddit-depression-cleaned` (derived from the Kaggle dataset `infamouscoder/depression-reddit-cleaned`), CC0-1.0 according to the dataset card.
- **Bangla:** the GitHub repository `abdulhasibuddin/Depression-Analysis-from-Social-Media-Data-in-Bangla-Language-Applying-Deep-Recurrent-Neural-Network` (files `tweet_depressive_nondepressive_text.txt` and `_labels.txt` in the `Implementations` folder). The repository carries a GNU GPL v3 licence file and gives no separate terms for the data. Used here for non-commercial research only and not redistributed.

Please do not publish post text derived from these datasets.

## How to run

1. Open the notebooks in Google Colab and select a GPU runtime (T4 is enough).
2. Download the datasets from the sources above and place them where the first cell of `01_data_preparation.ipynb` expects them.
3. Run the notebooks in order (01, 02, 03).

Library versions: see the thesis appendix (Appendix A) or the first cell output of each notebook. [Add the output of `pip list` for transformers, torch, scikit-learn, datasets and accelerate here.]

## Settings

| Setting | English | Bangla |
|---|---|---|
| Maximum length | 256 tokens | 128 tokens |
| Epochs | 3 | 5 |
| Learning rate | 2e-5 | 3e-5 |
| Batch size | 16 | 16 |
| Weight decay | 0.01 | 0.01 |
| Warmup | 10% of steps | 10% of steps |
| Evaluation | one 80/10/10 split (7,610 posts), seeds 42–44 | stratified 5-fold CV (1,378 posts), seed 42 |

## Main results

Macro-F1 is the primary metric.

**English test set (761 posts), mean ± standard deviation over 3 seeds**

| Model | Macro-F1 |
|---|---|
| RoBERTa-base | 0.9860 ± 0.0020 |
| BERT-base | 0.9785 ± 0.0030 |
| DistilBERT | 0.9750 ± 0.0023 |
| TF-IDF (LinearSVM and logistic regression) | 0.9645 (95% bootstrap CI 0.951–0.978, SVM) |

**Bangla, pooled 5-fold cross-validation (1,378 posts), 95% bootstrap CI**

| Model | Macro-F1 |
|---|---|
| BanglaBERT, weighted loss | 0.813 [0.785, 0.839] |
| BanglaBERT, plain loss | 0.810 [0.783, 0.836] |
| XLM-RoBERTa, weighted loss | 0.698 [0.671, 0.727] |
| XLM-RoBERTa, plain loss | 0.659 [0.629, 0.690] |
| TF-IDF LinearSVM | 0.698 [0.666, 0.727] |
| TF-IDF logistic regression | 0.697 |

The English and Bangla results come from different datasets and are not ranked against each other. Known limitations: weak or broad labels in both datasets, a small Bangla dataset after deduplication, one English split, unstable XLM-RoBERTa training, truncation of long posts, and timings measured on a GPU for Transformers but a CPU for TF-IDF. See the thesis for details.

## Result files to include in this repository

These contain no post text:

- `results/` summary tables (metrics, efficiency, error agreement, error patterns, exact McNemar results for all seeds, Fisher's exact test results)
- `predictions/` row index, true label, predicted label and class score per model
- `figures/` confusion matrices and the performance-versus-speed figure

## Do not upload

- the `data/` folder and the train, validation and test files (they contain post text)
- the `private_review/` folder and any sheet that contains post text

## Use of AI assistance

An AI assistant (Claude, Anthropic) was used during this project. See the disclosure statement in the thesis for what it was used for.

## Licence and citation

Code licence: [to be chosen by the author]. If you use this code, please cite the thesis: [author, title, university, year].
