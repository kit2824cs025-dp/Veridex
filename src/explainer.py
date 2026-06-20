import re
import html
import numpy as np
from src.model import predict_fake_news

# Basic list of English stop words to exclude from explanations
STOP_WORDS = set([
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can",
    "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having",
    "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself", "him", "himself", "his", "how",
    "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself",
    "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such", "than", "that", "that's", "the",
    "their", "theirs", "them", "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll",
    "they're", "they've", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
    "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where",
    "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would", "wouldn't",
    "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
])

def analyze_style_metrics(text):
    """
    Computes lexical and stylistic metrics from the text.
    """
    words = [w.strip(".:;!?()\"'") for w in text.split() if w.strip()]
    if not words:
        return {
            "caps_ratio": 0.0,
            "excl_density": 0.0,
            "sensationalism": 0.0,
            "subjectivity": 0.0
        }
        
    caps_count = sum(1 for w in words if w.isupper() and len(w) > 1)
    caps_ratio = (caps_count / len(words)) * 100
    
    excl_count = text.count("!")
    excl_density = (excl_count / len(words)) * 100
    
    # Emotional lexical search
    emotional_cues = ["shocking", "unbelievable", "secret", "elites", "cabal", "conspiracy", "hiding", "leak", "warning", "miracle"]
    cue_hits = sum(1 for w in words if w.lower() in emotional_cues)
    sensationalism = min(100.0, (cue_hits * 15.0) + (caps_ratio * 2.0) + (excl_count * 10.0))
    
    # Subjective vs objective words
    subjective_words = ["horrifying", "sinister", "terrible", "unbelievable", "mind-blowing", "deadly", "corrupt", "secretly"]
    objective_words = ["reported", "announced", "published", "recommended", "clarified", "data", "statistics", "study"]
    
    sub_count = sum(1 for w in words if w.lower() in subjective_words)
    obj_count = sum(1 for w in words if w.lower() in objective_words)
    total_sentiment = sub_count + obj_count
    
    if total_sentiment > 0:
        subjectivity = (sub_count / total_sentiment) * 100
    else:
        subjectivity = 30.0 # base baseline
        
    return {
        "caps_ratio": round(caps_ratio, 2),
        "excl_density": round(excl_density, 2),
        "sensationalism": round(sensationalism, 2),
        "subjectivity": round(subjectivity, 2)
    }

def get_word_importances(text, model_type="auto", max_words_to_test=20):
    """
    Computes local word importances using leave-one-out perturbation analysis.
    """
    # 1. Base prediction
    base_res = predict_fake_news(text, model_type, apply_heuristics=False)
    base_real_prob = base_res["prob_real"]
    
    # Clean text to list of alphanumeric tokens
    tokens = re.findall(r'\b\w+\b', text.lower())
    content_tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    
    # Get unique words and count frequencies
    unique_words, counts = np.unique(content_tokens, return_counts=True)
    
    # Sort unique words by frequency and select top N to test to save execution time
    sorted_idx = np.argsort(counts)[::-1]
    words_to_test = unique_words[sorted_idx][:max_words_to_test]
    
    real_indicators = []
    fake_indicators = []
    
    for word in words_to_test:
        # Create perturbed text with the word removed
        # Match case-insensitively using regex word boundary
        perturbed_text = re.sub(r'\b' + re.escape(word) + r'\b', '', text, flags=re.IGNORECASE)
        
        # Predict on perturbed text
        perturbed_res = predict_fake_news(perturbed_text, model_type, apply_heuristics=False)
        perturbed_real_prob = perturbed_res["prob_real"]
        
        # Importance: original Real probability - perturbed Real probability
        # If diff > 0, removing the word reduced Real probability -> word supports REAL classification
        # If diff < 0, removing the word increased Real probability -> word supports FAKE classification
        diff = base_real_prob - perturbed_real_prob
        
        if abs(diff) > 0.0001:
            if diff > 0:
                real_indicators.append((word, float(diff)))
            else:
                fake_indicators.append((word, float(-diff)))
                
    # Sort lists by impact
    real_indicators.sort(key=lambda x: x[1], reverse=True)
    fake_indicators.sort(key=lambda x: x[1], reverse=True)
    
    return real_indicators[:6], fake_indicators[:6]

def generate_explanation_html(text, real_indicators, fake_indicators):
    """
    Generates HTML version of the text with highlighted keywords and tooltips.
    """
    if not text.strip():
        return ""
        
    highlighted = html.escape(text)
    
    # Map words to metadata for replacement
    all_indicators = []
    for word, weight in real_indicators:
        all_indicators.append((word, weight, "real"))
    for word, weight in fake_indicators:
        all_indicators.append((word, weight, "fake"))
        
    # Sort by length descending to prevent partial replacements (e.g. replacing 'war' inside 'warning')
    all_indicators.sort(key=lambda x: len(x[0]), reverse=True)
    
    placeholders_map = {}
    
    # We replace words with a unique placeholder tag using a callable
    for idx, (word, weight, category) in enumerate(all_indicators):
        placeholder = f"__HIGHLIGHT_PLACEHOLDER_{idx}__"
        color = "rgba(16, 185, 129, 0.25)" if category == "real" else "rgba(239, 68, 68, 0.25)"
        border = "1px solid #10b981" if category == "real" else "1px solid #ef4444"
        text_color = "#34d399" if category == "real" else "#f87171"
        tooltip = f"Attribution Impact: {weight:+.4f}"
        
        # Match case-insensitively with word boundaries
        pattern = re.compile(r'\b(' + re.escape(word) + r')\b', re.IGNORECASE)
        
        def make_repl(match, col=color, b=border, tc=text_color, tip=tooltip, pl=placeholder):
            original_word = match.group(1)
            html_repl = (
                f'<span style="background-color: {col}; border: {b}; color: {tc}; '
                f'border-radius: 4px; padding: 2px 4px; font-weight: 500; cursor: help;" '
                f'title="{tip}">{original_word}</span>'
            )
            placeholders_map[pl] = html_repl
            return pl
            
        highlighted = pattern.sub(make_repl, highlighted)
        
    # Resolve placeholders back to HTML
    for placeholder, html_repl in placeholders_map.items():
        highlighted = highlighted.replace(placeholder, html_repl)
        
    # Replaces newlines with HTML linebreaks for correct rendering
    highlighted = highlighted.replace("\n", "<br/>")
    
    return highlighted

def explain_prediction(text, model_type="auto"):
    """
    Combines model prediction, word attribution, style metrics, and explanations.
    """
    res = predict_fake_news(text, model_type)
    real_ind, fake_ind = get_word_importances(text, model_type)
    style = analyze_style_metrics(text)
    
    # Render highlights
    html_text = generate_explanation_html(text, real_ind, fake_ind)
    
    # Human-readable explanations
    explanation_points = []
    
    if res["verdict"] == "Real":
        explanation_points.append("The article is classified as **REAL** with high probability.")
        if len(real_ind) > 0:
            words_str = ", ".join([f"'{w[0]}'" for w in real_ind[:3]])
            explanation_points.append(f"Strong lexical credibility cues found in words: {words_str}.")
        if style["sensationalism"] < 25:
            explanation_points.append("The writing style is formal, informative, and lacks clickbait markers.")
        if style["caps_ratio"] < 5:
            explanation_points.append("Proper use of capitalization indicates professional editorial standards.")
    else:
        explanation_points.append("Warning: The article is flagged as **FAKE / UNRELIABLE**.")
        if len(fake_ind) > 0:
            words_str = ", ".join([f"'{w[0]}'" for w in fake_ind[:3]])
            explanation_points.append(f"Sensationalist or conspiratorial vocab cues detected: {words_str}.")
        if style["sensationalism"] > 40:
            explanation_points.append(f"High stylistic sensationalism index ({style['sensationalism']}%) matches known fake news styling.")
        if style["caps_ratio"] > 8:
            explanation_points.append(f"Excessive capitalized words ({style['caps_ratio']}%) suggests emotional framing or shouting tone.")
        if style["excl_density"] > 1.5:
            explanation_points.append("High exclamation mark density indicates non-professional and dramatic styling.")
            
    if len(explanation_points) == 0:
        explanation_points.append("Stylistic indicators fall within normal parameters; model prediction is based on semantic features.")
        
    return {
        "verdict": res["verdict"],
        "confidence_score": res["confidence_score"],
        "model_used": res["model_used"],
        "style_metrics": style,
        "real_indicators": real_ind,
        "fake_indicators": fake_ind,
        "highlighted_html": html_text,
        "explanations": explanation_points
    }
