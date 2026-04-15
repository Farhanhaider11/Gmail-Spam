# Spam Email Classifier

A production-ready spam email classifier built with Python, Scikit-learn, FastAPI, and a lightweight HTML/CSS/JS frontend. The application accepts raw email text, preprocesses it, converts it with TF-IDF, and predicts `spam` or `not spam` using a Multinomial Naive Bayes model.

## Features

- Raw email text classification
- Text preprocessing with lowercasing, tokenization, stopword removal, and stemming
- TF-IDF vectorization
- Multinomial Naive Bayes training and inference
- Saved model artifacts with pickle
- FastAPI prediction API with validation and error handling
- CORS enabled
- Logging included
- Simple responsive frontend
- Docker support
- Retraining script with automatic dataset download and evaluation metrics

## Project Structure

```text
.
├── app
│   ├── main.py
│   ├── models
│   │   └── schemas.py
│   ├── routes
│   │   └── predict.py
│   └── services
│       ├── logging_config.py
│       ├── model_service.py
│       └── preprocessing.py
├── data
│   └── spam_dataset.csv
├── frontend
│   ├── app.js
│   ├── index.html
│   └── styles.css
├── saved_models
├── Dockerfile
├── README.md
├── requirements.txt
└── train_model.py
```

## Local Setup

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Train the model

```bash
python3 train_model.py
```

The training script will:

- Download the UCI SMS Spam Collection dataset automatically
- Cache the raw dataset in `data/SMSSpamCollection`
- Build a fast training subset for quick model creation
- Save a CSV snapshot to `data/spam_dataset.csv`

This creates:

- `saved_models/spam_classifier.pkl`
- `saved_models/tfidf_vectorizer.pkl`
- `saved_models/metrics.json`

### 3. Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in your browser.

## API

### `POST /predict`

Request:

```json
{
  "text": "Congratulations! You have won a free reward."
}
```

Response:

```json
{
  "prediction": "spam",
  "confidence": 0.9734
}
```

### `GET /health`

Returns application and model readiness status.

## Model Training and Evaluation

The training script:

- Downloads the SMS Spam Collection dataset from UCI
- Samples a small subset for fast training
- Applies preprocessing automatically
- Splits data into train/test sets
- Trains a `TfidfVectorizer` + `MultinomialNB` pipeline
- Saves metrics including:
  - Accuracy
  - Precision
  - Recall
  - Confusion matrix

Example metrics output is stored in `saved_models/metrics.json` after training.

## Docker

Build:

```bash
docker build -t spam-email-classifier .
```

Run:

```bash
docker run -p 8000:8000 spam-email-classifier
```

## Deploy on Render

### Option 1: Native Python service

- Create a new Web Service in Render
- Set the build command to:

```bash
pip install -r requirements.txt && python3 train_model.py
```

- Set the start command to:

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

### Option 2: Docker

- Create a new Web Service from the repository
- Select the Docker environment
- Render will detect and use the included `Dockerfile`

## Notes

- The dataset URL used by the trainer is `https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip`.
- The trainer intentionally uses a small sampled subset and a lightweight TF-IDF setup to optimize for speed over best possible accuracy.
