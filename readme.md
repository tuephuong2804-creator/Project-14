# YouTube Comment Sentiment Analysis

## Description

This project performs sentiment analysis on YouTube comments using machine learning techniques. The goal is to classify text into three sentiment categories: **positive, neutral, and negative**.

## Dataset

The dataset consists of real-world YouTube comments.
Some corrupted rows were removed during preprocessing to ensure data quality.

## Methods

* Data cleaning and preprocessing
* TF-IDF vectorization with bigrams
* Logistic Regression model

## Evaluation

The model is evaluated using:

* Accuracy score
* Classification report (Precision, Recall, F1-score)

## Visualization

A bar chart is used to display the distribution of predicted sentiment classes.

## How to Run

1. Install dependencies:

```
pip install -r requirements.txt
```

2. Run the program:

```
python main.py
```

## Example Output

* Accuracy score printed in console
* Classification report
* Bar chart visualization
* Prediction for a sample sentence

## Conclusion

The model successfully classifies YouTube comments into three sentiment categories, demonstrating the effectiveness of TF-IDF and Logistic Regression for text classification tasks.
