# Text sentiment identification project

**Title:** Test sentiment identification project  
**Author:** OBIBI Oghenofegor Gregory  
**Contact:** oghenofegor.obibi@gmail.com  
**Date:** June 4, 2026  

---

## Project Overview
This repository contains an end-to-end Machine Learning and Deep Learning pipeline focused on text analysis and sentiment prediction. By leveraging Python's rich data science ecosystem, the project processes text sequences, builds robust TF-IDF embedding vectors, and deploys multiple statistical and machine learning classifiers—culminating in an optimized Logistic Regression model for production usage.

---

## Dataset
The model is trained and evaluated on a robust dataset containing over 1.6 million entries. Due to large file size limitations on GitHub, the source data can be downloaded directly from the following cloud mirror:

📥 **[Download Dataset from Google Drive](https://drive.google.com/file/d/1Z5HLkWLB1J0ExDIFoauMbvMXCRQmraBU/view?usp=drive_link)**

### Data Fields:
* **Category**: Target sentiment labels.
* **ID**: Unique identifiers for each message.
* **Date-time**: Temporal markers for collection.
* **Query**: Specific search queries used during scraping (if applicable).
* **Username**: Handle of the content creators.
* **Tweets**: Raw unstructured text contents used as model features.

---

## Technical Pipeline

### 1. Exploratory Data Analysis & Preprocessing
* Initial data distribution checks and column structure adjustments are performed using `pandas` and `numpy`.
* Missing values and anomalies are filtered out to ensure input quality.
* Data visualizations are generated using `matplotlib` and `seaborn` to check class balance across target categories.

### 2. Feature Extraction & Vectorization
* Text processing pipelines convert raw string data into meaningful structural representations.
* Tokenization strategies break text features down to analyze character patterns, structural contexts, and individual token counts.
* **TF-IDF Vectorization** scales token frequencies dynamically, highlighting uniquely descriptive words while suppressing universal stopwords.

### 3. Model Architecture & Selection
A comparative architecture approach was taken, benchmarking classic probabilistic models against linear decision boundaries:
* **Naive Bayes Classifier**: Implemented to provide a baseline statistical inference model.
* **Logistic Regression Classifier**: Chosen for final serialization due to its superior generalization capabilities and efficient high-dimensional hyper-plane separation.

### 4. Model Evaluation
The predictive capabilities of the classifiers are rigorously examined using multi-faceted evaluation workflows:
* **Confusion Matrices**: To isolate false positives and false negatives.
* **Classification Reports**: Measuring precise `Precision`, `Recall`, and `F1-score` metrics per classification group.
* **Receiver Operating Characteristic (ROC) Curve**: Computed alongside **Area Under the Curve (AUC)** score calculations using `sklearn.metrics` to guarantee maximum threshold discriminative capacity.

---

## Getting Started

### Prerequisites
Make sure your Python environment has the following libraries installed:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
