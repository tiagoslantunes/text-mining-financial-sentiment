# Financial tweet sentiment classification

Group project for the Text Mining course at NOVA IMS (2025/2026), graded with the maximum mark. The task is to label English finance tweets as Bearish, Bullish or Neutral. The work goes from data-quality checks and sparse baselines to fine-tuned transformers, an ensemble of eight of them, and finally a single FinBERT model distilled from that ensemble. The distilled model is the one we submitted: out-of-fold macro-F1 of 0.914 and accuracy of 0.933 over 10 stratified folds, close to the 0.920 macro-F1 of the ensemble it learned from.

Authors: Alexandra Varela, Francisca Fernandes, Mariana Melo and Tiago Antunes. The original group commits were recovered into this repository's history; [docs/history.md](docs/history.md) explains how.

## What to read

- [tm_final_33.ipynb](tm_final_33.ipynb): the submitted pipeline.
- [tm_tests_33.ipynb](tm_tests_33.ipynb): the experiments behind it (EDA, ablations, model comparisons, ensembles, significance tests).
- [docs/report.pdf](docs/report.pdf): the final report.
- [MODEL_CARD.md](MODEL_CARD.md): intended use and limitations.

Both notebooks are committed with their outputs, so they can be read without a GPU or a local install.

## Results

The training set has 9,543 labelled tweets. Transformer results are out-of-fold over the same 10 stratified folds (seed 42), so every prediction comes from a model that never saw that tweet.

The submitted model, a distilled FinBERT with 110M parameters, reaches an out-of-fold macro-F1 of 0.9139 and accuracy of 0.9334. The soft-voting ensemble of eight encoders that it was distilled from reaches a macro-F1 of 0.9201, so the single model keeps most of the ensemble's performance at the inference cost of one model.

Per-class F1 for the submitted model is 0.871 (Bearish), 0.917 (Bullish) and 0.954 (Neutral). Most errors are between Neutral and one of the directional classes; Bearish and Bullish are rarely confused with each other.

![Out-of-fold confusion matrix for the distilled FinBERT model](results/figures/confusion_matrix_distilled.png)

Model and ensemble selection used these same out-of-fold scores, so they are not an independent estimate after selection.

## What we tried

- Data quality: class imbalance, tweet length, cashtags, broken encodings, near-duplicates, label noise and train/test shift.
- Preprocessing: light Unicode repair with `ftfy` against progressively more aggressive cleaning.
- Features and classical models: bag-of-words, word and character TF-IDF, Word2Vec, GloVe, SBERT and frozen transformer embeddings, over 68 model/feature combinations.
- Transformers: GPT-2, FinBERT, RoBERTa, DeBERTa and finance- or Twitter-specific encoders.
- Soft-voting ensembles, then knowledge distillation into one FinBERT student.
- An offline agent that routes each tweet to VADER, LightGBM on SBERT embeddings, or FinBERT, with no proprietary APIs ([notebooks/08_Agentic_Workflow.ipynb](notebooks/08_Agentic_Workflow.ipynb)).

## Running it

We used Python 3.11. A CUDA GPU helps for transformer training but is not needed for the final notebook or the tests.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Run `tm_final_33.ipynb` from the repository root. With the committed probability caches it takes about two minutes and rebuilds `pred_33.csv`. Without them it reruns distillation from the teacher probabilities, which needs a GPU. Command-line reproduction, configurations and expected runtimes are in [docs/reproducibility.md](docs/reproducibility.md).

Model weights and dense embeddings are not committed. Metrics, out-of-fold probabilities and the small agent model are, under [results/](results).

## Data

The course data matches the [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) dataset: 11,931 tweets, labelled 0 = Bearish, 1 = Bullish, 2 = Neutral. Locally that is 9,543 labelled training tweets and 2,388 test tweets without labels. The files keep the course format, including some encoding variants that the project analyses. See [data/README.md](data/README.md).

## Tests

GitHub Actions ([quality.yml](.github/workflows/quality.yml)) compiles the code, checks that the notebooks are valid JSON and runs the tests in `tests/`, which check the submission file, its copies and the class labels. Locally:

```bash
pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

## Licence

The code and written material are all rights reserved; see [LICENSE](LICENSE). The dataset keeps its own MIT licence. Citation metadata is in [CITATION.cff](CITATION.cff).

This is coursework, not financial advice or a trading system.
