import os
import joblib
import numpy as np

# Define paths
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
MODEL_PATH = os.path.join(PROJECT_DIR, "data", "model.joblib")
VECTORIZER_PATH = os.path.join(PROJECT_DIR, "data", "vectorizer.joblib")

# Pre-trained models configuration
BERT_MODEL_NAME = "mrm8488/bert-tiny-finetuned-fake-news-detection"

# Global references to models
_bert_pipeline = None
_tfidf_model = None
_tfidf_vectorizer = None

def get_bert_pipeline():
    global _bert_pipeline
    if _bert_pipeline is None:
        try:
            from transformers import pipeline
            # Load pipeline for text-classification
            _bert_pipeline = pipeline("text-classification", model=BERT_MODEL_NAME)
            print(f"Successfully loaded BERT model: {BERT_MODEL_NAME}")
        except Exception as e:
            print(f"Failed to initialize BERT model: {e}")
            _bert_pipeline = None
    return _bert_pipeline

def get_tfidf_model():
    global _tfidf_model, _tfidf_vectorizer
    if _tfidf_model is None or _tfidf_vectorizer is None:
        if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
            _tfidf_model = joblib.load(MODEL_PATH)
            _tfidf_vectorizer = joblib.load(VECTORIZER_PATH)
            print("Successfully loaded TF-IDF model and vectorizer.")
        else:
            print(f"TF-IDF model files not found at {MODEL_PATH}.")
            _tfidf_model = None
            _tfidf_vectorizer = None
    return _tfidf_model, _tfidf_vectorizer

def predict_fake_news(text, model_type="auto", apply_heuristics=True):
    """
    Predicts if the news text is Real or Fake.
    Returns:
        dict: {
            "verdict": "Real" | "Fake",
            "confidence_score": float (percentage),
            "model_used": str,
            "prob_real": float
        }
    """
    if not text.strip():
        return {
            "verdict": "Fake",
            "confidence_score": 0.0,
            "model_used": "None",
            "prob_real": 0.0
        }

    # Load style metrics locally to avoid circular imports
    from src.explainer import analyze_style_metrics
    style = analyze_style_metrics(text)
    word_count = len(text.split())

    # Attempt to use BERT if selected/auto
    model_used = "Rule-based Fallback"
    prob_real = 0.5
    
    if model_type in ["auto", "bert"]:
        pipeline_instance = get_bert_pipeline()
        if pipeline_instance is not None:
            try:
                truncated_text = " ".join(text.split()[:400])
                res = pipeline_instance(truncated_text)[0]
                label = res["label"]
                score = res["score"]
                
                if label.upper() in ["LABEL_1", "REAL", "1"]:
                    prob_real = score
                else:
                    prob_real = 1.0 - score
                    
                model_used = "BERT (bert-tiny)"
            except Exception as e:
                print(f"BERT prediction execution failed: {e}. Falling back to TF-IDF.")
                model_type = "tfidf"

    # Use TF-IDF Fallback if BERT failed/was bypassed
    if model_used == "Rule-based Fallback" or model_type == "tfidf":
        tf_model, tf_vectorizer = get_tfidf_model()
        if tf_model is not None and tf_vectorizer is not None:
            try:
                vec = tf_vectorizer.transform([text])
                prob_real = tf_model.predict_proba(vec)[0][1]
                model_used = "TF-IDF + Logistic Regression"
            except Exception as e:
                print(f"TF-IDF prediction execution failed: {e}")
                prob_real = 0.5

    # Apply stylistic heuristic adjustments if enabled
    if apply_heuristics:
        adjustments = 0.0
        
        # Bonuses for objective, formal writing
        if style["sensationalism"] < 15:
            adjustments += 0.20
        if style["subjectivity"] < 35:
            adjustments += 0.15
        if text.count("!") == 0:
            adjustments += 0.10
        if style["caps_ratio"] < 3:
            adjustments += 0.10
        if word_count > 80:
            adjustments += 0.05
            
        # Penalties for sensationalist, clickbait writing
        if style["sensationalism"] > 35:
            adjustments -= 0.20
        if style["subjectivity"] > 60:
            adjustments -= 0.15
        if text.count("!") > 0:
            adjustments -= 0.15
        if style["caps_ratio"] > 8:
            adjustments -= 0.10
            
        prob_real += adjustments
        prob_real = max(0.02, min(0.98, prob_real))
    
    if prob_real >= 0.5:
        verdict = "Real"
        confidence = round(prob_real * 100, 2)
    else:
        verdict = "Fake"
        confidence = round((1.0 - prob_real) * 100, 2)
        
    return {
        "verdict": verdict,
        "confidence_score": confidence,
        "model_used": model_used,
        "prob_real": prob_real
    }
