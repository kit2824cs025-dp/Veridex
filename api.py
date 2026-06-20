import os
import sys
from flask import Flask, request, jsonify

# Append current directory to path so src modules can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.model import predict_fake_news
from src.explainer import explain_prediction

app = Flask(__name__)

# Basic CORS headers handler
@app.after_request
def add_cors_headers(response):
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "Content-Type,Authorization")
    response.headers.add("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
    return response

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "Explainable Fake News Detector API"
    }), 200

@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({}), 200
        
    data = request.get_json() or {}
    text = data.get("text", "")
    model_type = data.get("model", "auto")
    
    if not text.strip():
        return jsonify({"error": "Empty text provided"}), 400
        
    try:
        prediction = predict_fake_news(text, model_type)
        return jsonify(prediction), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/explain", methods=["POST", "OPTIONS"])
def explain():
    if request.method == "OPTIONS":
        return jsonify({}), 200
        
    data = request.get_json() or {}
    text = data.get("text", "")
    model_type = data.get("model", "auto")
    
    if not text.strip():
        return jsonify({"error": "Empty text provided"}), 400
        
    try:
        explanation = explain_prediction(text, model_type)
        return jsonify(explanation), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Runs the Flask API locally on port 5000
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Flask REST API server on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
