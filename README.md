# 🛡️ VerideX: Explainable Fake News Detection System

VerideX is a focused, interview-ready Machine Learning system that classifies news articles as **Real** or **Fake** and provides local word-level explanations of its predictions.

The system is built entirely in Python using **Streamlit** for the frontend dashboard and **Flask** for the REST API backend. It leverages a modern NLP pipeline consisting of a pre-trained **BERT Transformer model** with a high-accuracy **TF-IDF + Logistic Regression fallback** (which achieves **93.59% classification accuracy** on real-world news articles).

---

## 🚀 Key Features

1. **Focused News Analysis:** Input raw news text and receive a binary classification (Real or Fake) with a confidence percentage.
2. **Model-Agnostic Explainability:** Uses a perturbative leave-one-out importance explainer to identify word-level attribution.
3. **Linguistic Highlights:** Interactive color-coded HTML output displaying suspicious words in **red** and credible words in **green**, complete with hover tooltips showing weight contributions.
4. **Style Analytics:** Calculates capitalization ratios, exclamation densities, subjectivity scores, and a custom sensationalism index.
5. **Unified Dashboard & REST API:** Demo the project using an interactive Streamlit UI, or show backend development skills using a Flask API.

---

## 🛠️ System Architecture

```
fake-news-detector/
├── app.py                  # Streamlit dashboard interface
├── api.py                  # Flask REST API server
├── requirements.txt        # Combined Python dependencies
├── README.md               # Developer documentation
├── data/
│   ├── generate_dataset.py # Downloads real-world dataset & trains TF-IDF fallback
│   ├── model.joblib        # Trained TF-IDF classifier
│   └── vectorizer.joblib   # Trained TF-IDF vectorizer
└── src/
    ├── __init__.py
    ├── model.py            # Model loader & predictor (BERT Tiny & TF-IDF Fallback)
    └── explainer.py        # Leave-one-out explainer & style analyzer
```

---

## 📊 Dataset & Model Performance

- **Source Dataset:** George McIntire Real/Fake News dataset (6,335 articles of real-world journalism and online fake stories).
- **Core Classifier:** pre-trained BERT Tiny (`mrm8488/bert-tiny-finetuned-fake-news-detection`, ~17MB) which loads quickly and runs fast on CPU.
- **Fallback Classifier:** TF-IDF Vectorizer (10,000 features, 1-2 ngrams) + Logistic Regression.
- **Fallback Accuracy:** **93.59%** on the validation set.

---

## ⚙️ Setup & Execution Instructions

### 1. Initialize Virtual Environment & Dependencies
Open a PowerShell terminal in the project directory and run:
```powershell
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Run the Streamlit Dashboard
Launch the visual web application:
```powershell
.\venv\Scripts\streamlit.exe run app.py
```
*(Access the app at `http://localhost:8501`)*

### 3. Run the Flask REST API
Start the API backend server:
```powershell
.\venv\Scripts\python.exe api.py
```
*(Access the API at `http://localhost:5000`)*

#### API Endpoints:
- **POST `/api/predict`**
  - **Payload:** `{"text": "Your article content here...", "model": "auto"}`
  - **Response:** `{"verdict": "Real", "confidence_score": 93.6, "model_used": "TF-IDF + Logistic Regression", "prob_real": 0.936}`
  
- **POST `/api/explain`**
  - **Payload:** `{"text": "Your article content here...", "model": "auto"}`
  - **Response:** Returns the full explanation report including style metrics, keyword indicators, and the highlighted HTML format.

### 4. Run the Automated Tests
Verify all system endpoints and pipeline logic:
```powershell
.\venv\Scripts\python.exe -m unittest tests/test_pipeline.py
```
