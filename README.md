# Fake News Detection

NLP text classification pipeline using TF-IDF n-grams and linear/ensemble classifiers to detect fake news.

## Project Architecture

```text
fake-news-detection-nlp/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** Fake or Real News Dataset
- **Source:** Public Fake/Real News Corpus (6,335 labeled news articles)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `6335`
- **N Classes:** `2`
- **Avg Word Count:** `786.8`
- **Class Distribution:** `{'0': 3171, '1': 3164}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `LinearSVC`

| Model | accuracy | precision | recall | f1 |
|---|---:|---:|---:|---:|
| MultinomialNB | 0.8998 | 0.8869 | 0.9163 | 0.9013 |
| LogisticRegression | 0.9242 | 0.9087 | 0.9431 | 0.9256 |
| LinearSVC | 0.9408 | 0.9332 | 0.9494 | 0.9413 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Text Length
![eda_text_length](reports/figures/eda_text_length.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/fake-news-detection-nlp.git
cd fake-news-detection-nlp
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Bag-of-words / TF-IDF features can overfit to publisher-specific phrasing.
- Does not perform external fact-checking against knowledge graphs.

## Future Improvements

- Fine-tune a pretrained transformer (e.g., DistilBERT) for contextual semantics.
- Add source credibility metadata and claim-verification retrieval.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-08`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
