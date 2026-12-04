# Consumer Complaint Routing System

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-4A90E2?style=flat-square)
![Gensim](https://img.shields.io/badge/Gensim-5C2D91?style=flat-square)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

## Motivation & Project Overview

Consumer complaint systems receive large volumes of unstructured text and must route each complaint to the team responsible for it. This project compares two text representations for a five-class routing task:

- TF-IDF.
- Mean Word2Vec vectors from a skip-gram model.

The final goal is to determine which representation produces the more reliable classifier and explain how preprocessing and representation choices affect the result.

## Problem Description

Each complaint contains a free-text narrative and a product label. The task is to use the narrative to predict one of five financial product teams.

The five target classes are:

- Checking or savings account.
- Credit card or prepaid card.
- Credit reporting, credit repair services, or other personal consumer reports.
- Debt collection.
- Mortgage.

The dataset contains 40,000 complaints: 8,000 examples from each class.

## Text Processing Pipeline

Preprocessing is performed once, and the resulting token lists are reused for both representations:

1. Convert text to lowercase.
2. Remove URLs.
3. Remove CFPB `XXXX` anonymisation placeholders, including placeholders joined to words.
4. Remove digits, dates, and currency expressions.
5. Tokenize the text.
6. Remove stopwords and tokens with fewer than three characters.
7. Apply lemmatization.

The tokens are saved to disk so that the preprocessing step runs only once.

### `XXXX` Placeholder Decision

The `XXXX` placeholders are removed. They are anonymisation artifacts rather than meaningful customer language. Although their frequency differs between classes, they add noise and can cause the model to learn masking behavior instead of the complaint's actual content.

## Train / Test Setup

- Fixed random seed: `42`.
- Split: 80% training and 20% test.
- Stratified split to preserve exactly 1,600 test examples per class.
- Identical training and test tokens for both representations.
- Identical classifier: `LogisticRegression(max_iter=1000, random_state=42)`.
- Evaluation metrics: weighted accuracy, precision, recall, and F1.

## Representation A: TF-IDF

`TfidfVectorizer` is fitted only on rejoined training tokens and then used to transform both sets.

Configuration:

- `token_pattern=r'\S+'` to preserve the existing tokenization.
- `lowercase=False` because preprocessing already lowercases the text.
- `min_df=2` to remove rare one-document training tokens.
- Unigram features only.

This representation retains 11,173 features, giving the classifier separate weights for many highly informative complaint terms.

## Representation B: Word2Vec

A Gensim skip-gram model is trained on the training complaints only.

| Parameter | Value | Justification |
|---|---:|---|
| `vector_size` | 100 | Captures useful topic similarity while remaining efficient for this corpus |
| `window` | 5 | Uses a local context window large enough to learn word relationships |
| `sg` | 1 | Requests the skip-gram variant |
| `min_count` | 2 | Removes extremely rare words while preserving useful vocabulary |
| `epochs` | 20 | Provides enough repeated training passes for stable vectors |

Each complaint is represented by the mean vector of its known words:

- Out-of-vocabulary test words are skipped.
- Empty complaints receive a zero vector.
- Training-only vocabulary prevents test-set leakage.
- A zero vector for empty complaints is deterministic and avoids inventing word information.

Because word-vector scales are uneven, a `StandardScaler` is fitted on the training vectors and applied to both sets.

## Results

Both representations use 32,000 training complaints and 8,000 test complaints.

| Representation | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.8831 | 0.8832 | 0.8831 | 0.8831 |
| Word2Vec (skip-gram, mean) | 0.8648 | 0.8647 | 0.8648 | 0.8647 |

TF-IDF is the better representation in this experiment. It leads across every metric and routes 147 more test complaints correctly. It preserves distinctive product words as individual features, while averaged Word2Vec vectors compress the entire complaint into 100 dimensions and can dilute rare but highly informative terms.

## Error Analysis

The TF-IDF model misclassified 935 of 8,000 test complaints.

The largest error concentrations occur between related financial topics:

- Credit reporting versus debt collection.
- Checking or savings accounts versus credit cards.

Five misclassified examples are included and inspected in the notebook. The notebook selects these cases reproducibly with `random_state=42`.

## Repository Structure

```text
Consumer Complaint Routing System/
├── data/
│   ├── complaints.csv
│   ├── complaints_tokens.pkl
│   └── w2v_skipgram.model
├── src/
│   └── consumer_complaint_routing_system/
│       ├── __init__.py
│       └── notebook.ipynb
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

The `data/` directory is intentionally gitignored because it contains the source dataset and generated preprocessing and model artifacts.

## Setup & Reproducibility

### Prerequisites

- Python 3.13 or newer.
- [uv](https://docs.astral.sh/uv/) for environment and dependency management.
- Jupyter support for running the notebook.

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd "Consumer Complaint Routing System"
```

### 2. Create the environment

```bash
uv sync
```

### 3. Add the dataset

Place `complaints.csv` in the `data/` directory. The file must contain:

- `Consumer complaint narrative`
- `Product`

The assignment source archive is also excluded from version control.

### 4. Run the notebook

```bash
uv run jupyter notebook src/consumer_complaint_routing_system/notebook.ipynb
```

Run the cells from top to bottom. The notebook:

1. Loads and validates the data.
2. Applies preprocessing once.
3. Performs the stratified train/test split.
4. Trains TF-IDF and skip-gram representations.
5. Trains the same logistic-regression classifier on both representations.
6. Reports weighted metrics.
7. Analyzes misclassified examples.

## Dependencies

The project dependencies are declared in `pyproject.toml`:

- pandas
- scikit-learn
- NLTK
- Gensim
- ipykernel
- Jupyter

## Final Notes

This project demonstrates that text representation is a first-order modeling choice. On this dataset, TF-IDF is more effective than mean Word2Vec vectors because specific complaint vocabulary is highly discriminative across product classes.

## Future Enhancements

- Compare character n-grams or subword TF-IDF features.
- Tune Word2Vec dimensions, window size, and minimum count.
- Add cross-validation and confidence intervals.
- Compare logistic regression with linear SVM or multinomial Naive Bayes.
- Add repeated train/test splits to measure result stability.

## Team Members
- **Hady El Fadaly** - [GitHub](https://github.com/hadyelfadaly)
- **Yassin Mohy** - [GitHub](https://github.com/Yassin-Mohy)