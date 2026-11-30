# IMDB Movie Review Sentiment Analysis

An end-to-end Natural Language Processing (NLP) and supervised machine learning pipeline for binary sentiment classification using the **IMDB 50K Movie Reviews** dataset. This project compares a lexicon-based sentiment analysis approach (VADER) with classical machine learning classifiers using TF-IDF feature representations.

---

## Project Structure
```
IMDB-Sentiment-Analysis/
├── notebooks/
│   ├── 01_preprocessing_and_vader_baseline.ipynb
│   └── 02_tfidf_ml_classification.ipynb
├── models/
│   └── imdb_sentiment_logistic_regression.joblib
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Project Overview

1. **Data Cleaning & NLP Preprocessing (`01_preprocessing_and_vader_baseline.ipynb`)**
   - Removed **418** duplicate entries from the original 50,000 reviews, resulting in **49,582** unique reviews (`24,884` positive, `24,698` negative).
   - Checked for missing values and performed data quality validation.
   - Implemented a custom text preprocessing pipeline:
     - Lowercasing
     - HTML tag and URL removal
     - Non-alphabetic character removal
     - Word tokenization
     - Stopword removal while preserving negation words (no, not, nor, never, neither)
     - WordNet lemmatization

2. **Model Benchmarking & Hyperparameter Tuning (`02_tfidf_ml_classification.ipynb`)**
   - Partitioned the cleaned dataset using an **80/20 stratified train-test split** (`39,665` training / `9,917` test samples).
   - Implemented TF-IDF feature extraction using unigram and bigram representations.
   - Benchmarked three classical machine learning classifiers:
     - Logistic Regression
     - Linear Support Vector Classifier (Linear SVC)
     - Multinomial Naive Bayes
   - Compared model performance using **3-fold Stratified Cross-Validation** based on accuracy, macro precision, macro recall, and macro F1-score.
   - Optimized the Logistic Regression pipeline using `GridSearchCV` to identify the best combination of TF-IDF vocabulary size, n-gram range, and regularization strength.

---

## Experimental Results

### 1. Model Comparison: 3-Fold Stratified Cross-Validation
The following results represent the mean cross-validation performance on the training set.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8946 | 0.8948 | 0.8946 | 0.8946 (±0.0012) |
| Linear SVC | 0.8870 | 0.8871 | 0.8870 | 0.8870 (±0.0021) |
| Multinomial Naive Bayes | 0.8684 | 0.8687 | 0.8683 | 0.8683 (±0.0019) |

Logistic Regression achieved the highest cross-validation performance among the three baseline classifiers and was selected for further hyperparameter optimization.

### 2. VADER Lexicon-Based Baseline
VADER was evaluated independently on all 49,582 cleaned reviews using the original review text. The sentiment prediction was based on the VADER compound score (compound >= 0 for positive sentiment, otherwise negative).

| Metric | Score |
| :--- | :---: |
| Accuracy | 0.6969 |
| Macro Precision | 0.7188 |
| Macro Recall | 0.6963 |
| Macro F1-Score | 0.6887 |

**Note:** VADER was evaluated on the full cleaned dataset rather than the held-out test set, so these results are intended as a baseline reference rather than a directly equivalent test-set comparison.

### 3. Best Hyperparameters (`GridSearchCV`)
The Logistic Regression pipeline was optimized using 3-fold cross-validation with macro F1-score as the selection metric.
**Best parameters:**
- `tfidf__max_features`: `20000`
- `tfidf__ngram_range`: `(1, 2)`
- `classifier__C`: `1.0`

**Additional fixed settings:**
- `tfidf__min_df`: `2`
- `tfidf__max_df`: `0.95`
- `tfidf__sublinear_tf`: `True`
- `classifier__max_iter`: `1000`

**Best Cross-Validation Macro F1-Score: 0.8970**

### 4. Final Model Evaluation: Held-Out Test Set
The optimized Logistic Regression model was evaluated on the independent held-out test set containing 9,917 reviews.

**Overall Performance**

| Metric | Score |
| :--- | :---: |
| Test Accuracy | 90.13% |
| Macro Precision | 0.9014 |
| Macro Recall | 0.9012 |
| Macro F1-Score | 0.9013 | 
| Correct Predictions | 8,938 |
| Misclassified Predictions | 979 |

**Class-Level Performance**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.8943 | 0.9110 | 0.9026 | 4,977 |
| Negative | 0.9086 | 0.8915 | 0.9000 | 4,940 |

**Confusion Matrix**

| Actual / Predicted | Positive | Negative |
| :--- | :---: | :---: |
| Positive | 4,534 | 443 |
| Negative | 536 | 4,404 |

The optimized model correctly classified 8,938 out of 9,917 test reviews, achieving **90.13% accuracy**. Its macro F1-score of **0.9013** indicates balanced classification performance across positive and negative sentiment categories.

---

## Getting Started

### Prerequisites
Install the required dependencies:
```bash
pip install -r requirements.txt
```

Download the required NLTK resources if they are not already available:
```bash
python -c "import nltk; [nltk.download(r) for r in ['stopwords', 'punkt', 'punkt_tab', 'wordnet', 'vader_lexicon']]"
```

### Dataset Setup
1. Download `IMDB Dataset.csv` from Kaggle's IMDb Dataset of 50K Movie Reviews.
2. Place the dataset in the working directory used by the Jupyter kernel, or update `DATA_PATH` in the first notebook.
3. Run `01_preprocessing_and_vader_baseline.ipynb` to clean and preprocess the reviews. The notebook generates `preprocessed_imdb_data.csv`.
4. Run `02_tfidf_ml_classification.ipynb` to train, evaluate, and export the optimized Logistic Regression model.

**Model Output:**
```
models/
└── imdb_sentiment_logistic_regression.joblib
```
The output directory is created automatically when the second notebook is executed.

### Tech Stack
* Language: Python 3
* NLP & ML: `scikit-learn`, `NLTK`, `pandas`, `joblib`
* Visualization: `matplotlib`
