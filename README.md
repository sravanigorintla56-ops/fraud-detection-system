# Credit Card Fraud Detection System

## Overview

This project trains a machine learning model to detect fraudulent credit card transactions.

## Features

- Load credit card fraud dataset
- Train fraud detection model
- Evaluate accuracy, precision, recall, and F1-score
- Save trained model
- Predict fraud using Streamlit app
- Optional FastAPI endpoint

## Dataset

Download dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place `creditcard.csv` inside the `data/` folder.

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- FastAPI
- Joblib

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train Model

```bash
python train_model.py
```

## Run Streamlit App

```bash
streamlit run app.py
```

## Run FastAPI

```bash
uvicorn api:app --reload
```

## Author

Govardhan Chowdary
