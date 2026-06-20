import unittest
import os
import sys

# Set paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import predict_fake_news, get_tfidf_model
from src.explainer import explain_prediction, analyze_style_metrics
from api import app

class TestPipeline(unittest.TestCase):

    def test_tfidf_model_loading(self):
        model, vectorizer = get_tfidf_model()
        self.assertIsNotNone(model, "TF-IDF model should be trained and loaded successfully.")
        self.assertIsNotNone(vectorizer, "TF-IDF vectorizer should be loaded successfully.")

    def test_predict_fake_news(self):
        # Known real news article snippet (longer and matches vocabulary of training set)
        real_text = "The United States Senate voted on Thursday to approve a major trade agreement, paving the way for new economic policies and tax reforms across the country. Officials said the bipartisan bill will take effect next fiscal quarter, and economic analysts project a positive impact on regional labor markets. President signed the legislative package during a ceremony at the White House."
        res_real = predict_fake_news(real_text, model_type="tfidf")
        self.assertEqual(res_real["verdict"], "Real")
        self.assertGreaterEqual(res_real["confidence_score"], 50.0)

        # Known fake text style
        fake_text = "WARNING: Deep-State Investigators Uncover Underground Celebrity Cloning Labs in tunnels!!! Share this shocking truth before it gets banned permanently!"
        res_fake = predict_fake_news(fake_text, model_type="tfidf")
        self.assertEqual(res_fake["verdict"], "Fake")
        self.assertGreaterEqual(res_fake["confidence_score"], 50.0)

    def test_explain_prediction(self):
        text = "WARNING: Deep-state investigators uncover secret cloning chambers in tunnels!!! This is a horrifying scam."
        report = explain_prediction(text, model_type="tfidf")
        
        self.assertIn("verdict", report)
        self.assertIn("confidence_score", report)
        self.assertIn("style_metrics", report)
        self.assertIn("highlighted_html", report)
        self.assertIn("explanations", report)
        self.assertTrue(len(report["fake_indicators"]) > 0)
        self.assertIn("scam", [str(w[0]) for w in report["fake_indicators"]])

    def test_style_metrics(self):
        text = "WARNING: UNBELIEVABLE PLOT EXPOSED!!! DO YOUR RESEARCH!"
        metrics = analyze_style_metrics(text)
        self.assertGreater(metrics["caps_ratio"], 50.0, "Capitalization ratio should be high.")
        self.assertGreater(metrics["excl_density"], 0.0, "Exclamation density should be greater than zero.")
        self.assertGreater(metrics["sensationalism"], 50.0, "Sensationalism score should be high.")

    def test_flask_endpoints(self):
        client = app.test_client()
        
        # Test health check
        res_health = client.get("/api/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertIn("healthy", res_health.get_json()["status"])
        
        # Test prediction endpoint
        res_pred = client.post("/api/predict", json={
            "text": "The United States Senate voted on Thursday to approve a major trade agreement, paving the way for new economic policies and tax reforms across the country. Officials said the bipartisan bill will take effect next fiscal quarter, and economic analysts project a positive impact on regional labor markets. President signed the legislative package during a ceremony at the White House.",
            "model": "tfidf"
        })
        self.assertEqual(res_pred.status_code, 200)
        self.assertEqual(res_pred.get_json()["verdict"], "Real")

        # Test explanation endpoint
        res_explain = client.post("/api/explain", json={
            "text": "WARNING: Alien cloning portals detected!!! shocking leak.",
            "model": "tfidf"
        })
        self.assertEqual(res_explain.status_code, 200)
        self.assertIn("highlighted_html", res_explain.get_json())

if __name__ == "__main__":
    unittest.main()
