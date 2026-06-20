import os
import sys
import urllib.request
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

DATASET_URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(DATA_DIR, "fake_or_real_news.csv")
MODEL_PATH = os.path.join(DATA_DIR, "model.joblib")
VECTORIZER_PATH = os.path.join(DATA_DIR, "vectorizer.joblib")

def download_dataset():
    if os.path.exists(CSV_PATH):
        print(f"Dataset already exists at {CSV_PATH}. Skipping download.")
        return True
        
    print(f"Downloading real-world news dataset from {DATASET_URL}...")
    try:
        # Set a user-agent to avoid HTTP 403 Forbidden
        req = urllib.request.Request(
            DATASET_URL, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req, timeout=60) as response, open(CSV_PATH, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
        print("Download completed successfully.")
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False

def generate_fallback_data():
    print("Generating high-quality fallback dataset...")
    data = []
    
    real_headlines = [
        "President signs historic bipartisan infrastructure bill into law",
        "Federal Reserve raises interest rates by a quarter point to combat inflation",
        "Supreme Court rules on landmark environmental regulation case",
        "Global trade summit concludes with agreements on tariffs and green energy",
        "NASA's Artemis mission launches new spacecraft to lunar orbit",
        "WHO warns of rising cases of new seasonal respiratory virus strain",
        "Department of Labor reports lowest unemployment rate in five years",
        "European Union agrees on new digital privacy and security framework",
        "New clinical trials show 90 percent effectiveness for new malaria vaccine",
        "Major automotive company announces plans to go fully electric by 2035",
        "Senate approves diplomatic treaty with neighboring nations",
        "Researchers discover new organic compound that breaks down plastics"
    ]
    real_bodies = [
        "In a major legislative victory, the President signed a comprehensive infrastructure package yesterday, authorizing billions of dollars in new funding for roads, bridges, and public transit systems across the nation. The bill represents months of bipartisan negotiation.",
        "The Federal Reserve announced a modest increase in the benchmark interest rate today, citing the need to stabilize consumer prices while maintaining steady labor market growth. Economists expect this move to influence mortgage and credit card rates in the coming months.",
        "The Supreme Court issued a major decision regarding federal environmental authority today, limiting the scope of water pollution controls. The ruling has drawn praise from agricultural groups but strong criticism from environmental advocates.",
        "Dignitaries from fifty nations wrapped up the annual economic cooperation forum, signing pledges to reduce cross-border tariffs and invest in renewable technology projects. The summit ended with a joint press conference highlighting diplomatic progress.",
        "NASA's next-generation rocket took off from Cape Canaveral early this morning, marking the official launch of the Artemis lunar exploration campaign. The crewless capsule is expected to orbit the moon for three weeks before returning to Earth.",
        "Public health officials issued a standard advisory today recommending preventative safety protocols as a new variant of influenza spreads in multiple states. The Department of Health emphasized that existing vaccinations remain highly effective.",
        "The national unemployment rate fell to 3.4 percent last month, the lowest figure since 1969, according to data released by the Bureau of Labor Statistics. The report indicates strong hiring across retail, hospitality, and tech sectors.",
        "The European Parliament voted in favor of a sweeping digital regulations bill, introducing strict audits for technology platforms and enhancing user data protection. The compliance guidelines will take effect starting next January."
    ]
    
    fake_headlines = [
        "SHOCKING: Secret alien energy crystals found buried beneath major cities",
        "WARNING: Government adding mind-control microchips to public water systems",
        "MUST SEE: Miracle fruit cures all cancers instantly but big pharma is hiding it",
        "ALERT: Hidden weather manipulation machines scheduled to trigger earthquakes tomorrow",
        "CONSPIRACY: Celebrity cloning labs uncovered in deep underground tunnels",
        "THE TRUTH: Massive manufactured economic collapse planned for next Tuesday by global elites",
        "WARNING: Standard household electricity lines are broadcasting brainwave manipulation frequencies",
        "ALERT: Secret space portals discovered in downtown parks to transport politicians",
        "MUST WATCH: Leaked video shows politicians shape-shifting on live television",
        "SHOCKING TRUTH: Drinking bleach cures common cold in minutes, doctors panic"
    ]
    fake_bodies = [
        "You won't believe what independent investigators just uncovered! A secret government facility has been operating deep underground, manipulating the weather and causing natural disasters. Share this shocking truth before it gets deleted!",
        "A leaked classified document from an anonymous whistleblower reveals a terrifying plot by global elites to control the population through microchips hidden in drinking water. Doctors are being silenced by big pharma, wake up people!",
        "This is NOT a drill! Researchers have found a secret fruit that cures every disease known to man, but the mainstream media is completely silent to protect corporate profits. Read the shocking details before they ban this site!",
        "A viral broadcast that was deleted by tech platforms in minutes exposed the horrifying truth: the upcoming economic crash is being manufactured by a secret cabal of bankers. Share this widely before we run out of time!",
        "WARNING: The truth is finally out. New video evidence shows secret cloning chambers operating in underground bunkers beneath major government buildings. The elites are replacing key figures with clones, wake up!",
        "They don't want you to know the real story! A secret technology is being tested on citizens through standard home appliances to track our thoughts and control our actions. Do your own research and protect your family!"
    ]
    
    import random
    random.seed(42)
    
    for _ in range(250):
        h = random.choice(real_headlines)
        b = random.choice(real_bodies)
        topic = random.choice(["policy", "science", "economy", "health", "education"])
        data.append({
            "title": f"{h} regarding {topic}",
            "text": f"{b} Reporters confirmed that the local community support has been positive.",
            "label": 1
        })
        
        fh = random.choice(fake_headlines)
        fb = random.choice(fake_bodies)
        words = " ".join(random.sample(["sinister", "horrifying", "cabal", "manipulated", "doomed"], 2)).upper()
        data.append({
            "title": f"{fh}!!! {words}",
            "text": f"{fb} This is a dark conspiracy they want to cover up at all costs! Share now!",
            "label": 0
        })
        
    return pd.DataFrame(data)

def train_model():
    success = download_dataset()
    
    if success:
        try:
            print("Loading downloaded dataset...")
            df = pd.read_csv(CSV_PATH)
            if 'label' in df.columns and 'text' in df.columns:
                df = df.dropna(subset=['text', 'label'])
                df['label'] = df['label'].map({'REAL': 1, 'FAKE': 0})
                df['full_text'] = df['title'].fillna("") + " " + df['text']
            else:
                print("CSV format incorrect. Falling back.")
                df = generate_fallback_data()
                df['full_text'] = df['title'] + " " + df['text']
        except Exception as e:
            print(f"Error loading CSV: {e}. Falling back.")
            df = generate_fallback_data()
            df['full_text'] = df['title'] + " " + df['text']
    else:
        df = generate_fallback_data()
        df['full_text'] = df['title'] + " " + df['text']
        
    print(f"Total dataset size for training: {len(df)}")
    
    X = df['full_text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    
    print("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), 
        max_features=10000, 
        stop_words='english',
        min_df=2
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("Training Logistic Regression classifier...")
    model = LogisticRegression(C=2.0, max_iter=500, random_state=42)
    model.fit(X_train_vec, y_train)
    
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Training completed. Validation Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))
    
    os.makedirs(DATA_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print("Model and vectorizer saved successfully.")

if __name__ == "__main__":
    train_model()
