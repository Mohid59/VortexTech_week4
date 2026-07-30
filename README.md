# Sentiment Analysis — IMDB Movie Reviews

This project involves building a complete binary classification pipeline to predict the sentiment (positive or negative) of movie reviews. Sentiment analysis is a vital natural language processing (NLP) task with extensive business applications, such as automating the triage of customer support tickets, tracking brand sentiment, and monitoring product reviews.

In this capstone project, we process raw textual reviews through a comprehensive pipeline that includes cleaning, tokenisation, TF-IDF feature vectorisation, and training two robust machine learning models (Logistic Regression and Multinomial Naive Bayes) before evaluating their performance and running live predictions on unseen text.

## Dataset
We utilise the **NLTK `movie_reviews` corpus** (Pang & Lee, 2002), which is one of the most widely cited benchmarks for sentiment analysis.
- **Size:** 2,000 reviews
- **Balance:** Perfectly balanced (1,000 positive, 1,000 negative)
- *Source Note:* The dataset is downloaded automatically on the first run via `nltk.download('movie_reviews')` — no manual CSV download or authentication is required.

## Pipeline Overview

```text
Raw Text → Cleaning → Tokenisation → TF-IDF Vectorisation → Model Training → Evaluation → Live Prediction
```

## Models Trained
Two models were trained and compared to evaluate performance on the TF-IDF feature space:
1. **Logistic Regression:** Chosen as the primary baseline due to its strong performance on sparse textual data, speed, and high interpretability via coefficient weights.
2. **Multinomial Naive Bayes:** Chosen as a secondary classical text classification benchmark because of its probabilistic nature and extreme computational efficiency.

## Results

Both models were evaluated on a stratified 20% holdout test set (400 reviews). The evaluation yielded the following real metrics after full pipeline execution:

| Model               | Accuracy | F1 (weighted) | Precision | Recall |
|---------------------|----------|---------------|-----------|--------|
| Logistic Regression | 0.8425   | 0.8425        | 0.8427    | 0.8425 |
| Naive Bayes         | 0.8175   | 0.8172        | 0.8198    | 0.8175 |

Logistic Regression outperformed Naive Bayes across all metrics, proving superior at capturing the subtle weights of the sublinear TF-IDF features.

## Live Prediction Examples

The Logistic Regression pipeline was tested on 3 custom, completely unseen sentences:

1. **"This film was an absolute masterpiece — every scene left me in awe."**
   - Predicted: Positive (Confidence: 91.5%)
2. **"I wasted two hours of my life on this dreadful, poorly written movie."**
   - Predicted: Negative (Confidence: 94.7%)
3. **"It wasn't terrible, but I wouldn't say it was particularly good either."**
   - Predicted: Negative (Confidence: 68.2%)

## Limitations
1. **Sarcasm and irony:** The bag-of-words (TF-IDF) approach struggles to detect sarcasm. A review like *"What a 'great' film"* will likely be predicted as Positive due to the high weight of the word "great".
2. **Negation handling:** While incorporating bigrams helps capture simple phrases like *"not good"*, complex negation structures that span across multiple words (e.g., *"I would not say this was good in any way"*) often confuse the model.

## How to Run

1. Clone this repository.
2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Jupyter Notebook:
   ```bash
   jupyter notebook sentiment_analysis.ipynb
   ```
*Note: NLTK corpora and tokenisers will download automatically during the first execution of the notebook.*

## Repository Structure
```text
vortextech-aiml-week4/
├── .gitignore
├── README.md
├── requirements.txt
└── sentiment_analysis.ipynb
```

## Author
**AI Assistant** — VortexTech AI/ML Internship, Week 4 (Capstone)

## Internship Track Summary
- Week 1 — Data Cleaning & EDA (Titanic): github.com/...
- Week 2 — Binary Classification (Titanic survival prediction): github.com/...
- Week 3 — Regression & Clustering (California Housing + Iris): github.com/...
- Week 4 — NLP Sentiment Analysis (IMDB reviews): *this repo*
