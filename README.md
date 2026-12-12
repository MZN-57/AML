# Spam Email Classification with Ensemble Learning

Classifying SMS/email messages as **spam** or **ham** using NLP preprocessing and a comparison of ensemble methods: bagging, boosting and stacking.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MZN-57/AML/blob/main/SEC.ipynb)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

## Pipeline

1. **Data:** spam/ham message dataset downloaded from Kaggle.
2. **Preprocessing (NLTK):** lowercasing, punctuation and stop-word removal, tokenization and stemming (Porter).
3. **Exploration:** class distribution, message length analysis and word clouds for spam vs. ham.
4. **Features:** TF-IDF vectors.
5. **Models:**
   - Bagging: Random Forest, Bagged Decision Trees
   - Boosting: XGBoost
   - Stacking: base models combined with a Logistic Regression meta-classifier
6. **Evaluation:** accuracy, AUC-ROC, precision/recall per class, confusion matrices and ROC curves.

## Results

Test set of 1,115 messages (966 ham, 149 spam):

| Model | Accuracy | AUC-ROC | Precision (spam) | Recall (spam) |
|---|---|---|---|---|
| Random Forest | 0.976 | 0.983 | 0.992 | 0.826 |
| Bagged Decision Trees | 0.951 | 0.959 | 0.885 | 0.725 |
| XGBoost | 0.963 | 0.967 | 0.991 | 0.732 |
| **Stacking Classifier** | **0.986** | **0.987** | **0.993** | **0.899** |

Stacking gives the best result overall, mainly by catching more spam (higher recall) while keeping precision above 99%.

## How to run

Click the **Open in Colab** badge above, add your Kaggle credentials in the dataset cell, and run all cells.

## Tech stack

Python · scikit-learn · XGBoost · NLTK · Pandas · NumPy · Matplotlib · Seaborn · WordCloud
