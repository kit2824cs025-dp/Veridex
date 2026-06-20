import sys
import os

sys.path.append(os.path.join(os.getcwd()))

from src.model import predict_fake_news
from src.explainer import explain_prediction

real_news = """
LONDON (Reuters) - Inflation in the United Kingdom fell to a three-year low last month, driven by a sharp drop in energy costs and lower prices for clothing and footwear. The Office for National Statistics reported that the consumer prices index rose by 1.7% in the 12 months to September, down from 2.2% in August. The reading was lower than economists' expectations of 1.9%, paving the way for the Bank of England to cut interest rates at its upcoming monetary policy meeting in November. Policymakers have expressed confidence that inflationary pressures are stabilizing, though they warned that global supply chain volatility remains a risk.
"""

res = explain_prediction(real_news, model_type="tfidf")
print("VERDICT:", res["verdict"])
print("CONFIDENCE:", res["confidence_score"])
print("REAL INDICATORS:", res["real_indicators"])
print("FAKE INDICATORS:", res["fake_indicators"])
