import streamlit as st
import time
import os
import sys

# Append current directory to path so src modules can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.explainer import explain_prediction
from src.database import init_db, register_user, verify_user, save_history, get_history, clear_history

# Initialize SQLite database on startup
init_db()

# Set page config
st.set_page_config(
    page_title="VerideX - Explainable Fake News Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a professional, clean, premium Dark Violet UI
st.markdown("""
<style>
    /* Main container styling */
    .stApp {
        background-color: #0f0817;
        color: #f1ecf7;
        font-family: 'Inter', sans-serif;
    }
    
    /* Clean Title & Header styling */
    .title-container {
        padding: 1.75rem;
        background: linear-gradient(135deg, #1e0e2f 0%, #11071c 100%);
        border: 1px solid rgba(255, 158, 0, 0.12);
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    
    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #ff9e00; /* Primary brand color */
        margin: 0;
        letter-spacing: -0.02em;
    }
    
    .header-subtitle {
        font-size: 0.95rem;
        color: #bfaecf;
        margin-top: 5px;
        margin-bottom: 0;
    }
    
    /* Verdict cards */
    .verdict-box {
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    .verdict-real {
        background-color: rgba(16, 185, 129, 0.08);
        border: 2px solid #10b981;
        color: #10b981;
        font-weight: 800;
    }
    .verdict-fake {
        background-color: rgba(239, 68, 68, 0.08);
        border: 2px solid #ef4444;
        color: #ef4444;
        font-weight: 800;
    }
    
    /* Metric Cards */
    .metric-card {
        background-color: #1a0d26;
        border: 1px solid rgba(255, 158, 0, 0.1);
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        margin-top: 3px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_info" not in st.session_state:
    st.session_state.user_info = None
if "current_text" not in st.session_state:
    st.session_state.current_text = ""
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

# If not logged in, display the auth screen
if not st.session_state.logged_in:
    st.markdown("""
    <div style="text-align: center; margin-top: 2rem; margin-bottom: 2rem;">
        <h1 style="color: #ff9e00; font-size: 3rem; font-weight: 800; letter-spacing: -0.03em;">🛡️ VerideX</h1>
        <p style="color: #bfaecf; font-size: 1.15rem; margin-top: -10px;">Explainable Fake News Detector & Attribution Portal</p>
    </div>
    """, unsafe_allow_html=True)
    
    auth_col1, auth_col2, auth_col3 = st.columns([1, 2, 1])
    with auth_col2:
        st.markdown("""
        <style>
            .stTabs [data-baseweb="tab-list"] {
                gap: 12px;
                justify-content: center;
            }
            .stTabs [data-baseweb="tab"] {
                height: 50px;
                white-space: pre-wrap;
                background-color: #1a0d26;
                border-radius: 4px;
                color: #bfaecf;
                font-weight: 600;
            }
            .stTabs [aria-selected="true"] {
                background-color: #ff9e00 !important;
                color: #0f0817 !important;
            }
        </style>
        """, unsafe_allow_html=True)
        
        tab_login, tab_register = st.tabs(["🔒 Sign In", "📝 Create Account"])
        
        with tab_login:
            st.markdown("<h3 style='margin-top: 1rem;'>Sign In</h3>", unsafe_allow_html=True)
            login_username = st.text_input("Username", key="login_username_input").strip()
            login_password = st.text_input("Password", type="password", key="login_password_input").strip()
            login_btn = st.button("Sign In", type="primary", use_container_width=True)
            
            if login_btn:
                if not login_username or not login_password:
                    st.error("Please enter both username and password.")
                else:
                    user = verify_user(login_username, login_password)
                    if user:
                        st.session_state.logged_in = True
                        st.session_state.user_info = user
                        st.success("Successfully logged in!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
                        
        with tab_register:
            st.markdown("<h3 style='margin-top: 1rem;'>Register New Account</h3>", unsafe_allow_html=True)
            reg_username = st.text_input("Choose Username", key="reg_username_input").strip()
            reg_password = st.text_input("Choose Password", type="password", key="reg_password_input").strip()
            reg_confirm = st.text_input("Confirm Password", type="password", key="reg_confirm_input").strip()
            reg_btn = st.button("Create Account", type="primary", use_container_width=True)
            
            if reg_btn:
                if not reg_username or not reg_password or not reg_confirm:
                    st.error("Please fill in all fields.")
                elif reg_password != reg_confirm:
                    st.error("Passwords do not match.")
                elif len(reg_password) < 6:
                    st.error("Password must be at least 6 characters long.")
                else:
                    success = register_user(reg_username, reg_password)
                    if success:
                        st.success("Account successfully created! Please switch to the Sign In tab to log in.")
                    else:
                        st.error("Username is already taken. Please try another.")
    st.stop()

# --- Authenticated User Section ---
user_id = st.session_state.user_info["id"]
username = st.session_state.user_info["username"]
user_history = get_history(user_id)

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/color/96/shield.png", width=60)
st.sidebar.title("VerideX Control")
st.sidebar.markdown(f"👤 Active User: **{username}**")

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Model Setup")
model_choice = st.sidebar.selectbox(
    "Select NLP Classifier",
    options=["Auto-detect (BERT Tiny)", "TF-IDF + Logistic Regression (Fallback)"],
    index=0
)

model_type = "bert" if "BERT" in model_choice else "tfidf"

st.sidebar.markdown("---")
st.sidebar.subheader("📋 Query History")
if user_history:
    for idx, item in enumerate(user_history):
        verdict_icon = "🟢" if item["verdict"] == "Real" else "🔴"
        def load_hist_text(t=item["text"]):
            st.session_state.current_text = t
            st.session_state.text_input_area = t
            st.session_state.last_analysis = None
        st.sidebar.button(
            f"{verdict_icon} {item['title'][:22]}...", 
            key=f"hist_{idx}_{item['id']}", 
            on_click=load_hist_text,
            use_container_width=True
        )
        
    st.sidebar.write("")
    if st.sidebar.button("🗑️ Clear History", use_container_width=True):
        clear_history(user_id)
        st.session_state.current_text = ""
        st.session_state.text_input_area = ""
        st.session_state.last_analysis = None
        st.rerun()
else:
    st.sidebar.info("Audit log is empty.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Metrics Summary")
st.sidebar.markdown("""
- **Classifier Acc:** **93.59%**
- **Model Parameters:** ~4.4M
- **Training corpus:** George McIntire News
- **Theme:** Clean Dark Violet
""")

st.sidebar.markdown("---")
def logout_callback():
    st.session_state.logged_in = False
    st.session_state.user_info = None
    st.session_state.current_text = ""
    st.session_state.text_input_area = ""
    st.session_state.last_analysis = None
st.sidebar.button("🚪 Log Out", on_click=logout_callback, use_container_width=True)

# Top Professional Header Panel
st.markdown("""
<div class="title-container">
    <h1 class="header-title">🛡️ VerideX: Explainable Fake News Classifier</h1>
    <p class="header-subtitle">Evaluate the credibility of news texts and view word-attribution mappings instantly.</p>
</div>
""", unsafe_allow_html=True)

# Text Input Area
user_input = st.text_area(
    "Enter Article Content",
    value=st.session_state.current_text,
    placeholder="Paste the full body text of the news article here...",
    height=200,
    key="text_input_area"
)

# Submit & Clear Buttons
btn_col1, btn_col2, _ = st.columns([1, 1, 3])
with btn_col1:
    analyze_btn = st.button("Analyze Article", type="primary", use_container_width=True)
with btn_col2:
    def clear_text_callback():
        st.session_state.current_text = ""
        st.session_state.text_input_area = ""
        st.session_state.last_analysis = None
    st.button("Clear Input", on_click=clear_text_callback, use_container_width=True)

# Run Analysis Execution
if analyze_btn and user_input.strip():
    if len(user_input.split()) < 10:
        st.warning("Please enter a longer article text (minimum 10 words) for a reliable classification.")
    else:
        with st.spinner("Analyzing linguistic structures and vocab importances..."):
            start_time = time.time()
            report = explain_prediction(user_input, model_type)
            elapsed = time.time() - start_time
            
            # Save query to history
            title = user_input.strip().split("\n")[0]
            if len(title) > 35:
                title = title[:35] + "..."
            
            save_history(
                user_id=user_id,
                title=title,
                text=user_input,
                verdict=report["verdict"],
                confidence=report["confidence_score"]
            )
            
            st.session_state.last_analysis = {
                "report": report,
                "elapsed": elapsed
            }
            st.rerun()

elif analyze_btn:
    st.info("Please enter news article content before submitting.")

# Render Results Dashboard if available
if st.session_state.last_analysis:
    analysis = st.session_state.last_analysis
    report = analysis["report"]
    elapsed = analysis["elapsed"]
    
    st.markdown("---")
    
    # Dashboard Layout
    out_col1, out_col2 = st.columns([2, 3])
    
    with out_col1:
        # 1. Verdict display
        v_class = "verdict-real" if report["verdict"] == "Real" else "verdict-fake"
        st.markdown(f"""
        <div class="verdict-box {v_class}">
            <h2 style="margin: 0; font-size: 2rem; font-weight: 800; color: inherit; letter-spacing: 0.05em;">
                {report["verdict"].upper()}
            </h2>
            <span style="font-size: 0.85rem; opacity: 0.8;">Processed in {elapsed:.3f}s via {report["model_used"]}</span>
        </div>
        """, unsafe_allow_html=True)
        
        # 2. Confidence Indicator
        st.markdown("<h3 style='margin-bottom: 0.5rem;'>Confidence Indicator</h3>", unsafe_allow_html=True)
        st.metric("Credibility Probability", f"{report['confidence_score']}%")
        st.progress(report["confidence_score"] / 100.0)
        
        # 3. Analytics metrics cards
        st.markdown("<h3 style='margin-top: 1.5rem; margin-bottom: 0.75rem;'>Linguistic Style Analytics</h3>", unsafe_allow_html=True)
        grid_col1, grid_col2 = st.columns(2)
        with grid_col1:
            st.markdown(f"""
            <div class="metric-card">
                <span style="font-size: 0.85rem; color: #aaa; font-weight: 500;">Sensationalism Index</span>
                <div class="metric-value" style="color: #ff9e00;">{report['style_metrics']['sensationalism']}%</div>
            </div>
            """, unsafe_allow_html=True)
            st.write("")
            st.markdown(f"""
            <div class="metric-card">
                <span style="font-size: 0.85rem; color: #aaa; font-weight: 500;">Capitalization Ratio</span>
                <div class="metric-value" style="color: #06b6d4;">{report['style_metrics']['caps_ratio']}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        with grid_col2:
            st.markdown(f"""
            <div class="metric-card">
                <span style="font-size: 0.85rem; color: #aaa; font-weight: 500;">Tone Subjectivity</span>
                <div class="metric-value" style="color: #a855f7;">{report['style_metrics']['subjectivity']}%</div>
            </div>
            """, unsafe_allow_html=True)
            st.write("")
            st.markdown(f"""
            <div class="metric-card">
                <span style="font-size: 0.85rem; color: #aaa; font-weight: 500;">Exclamation Density</span>
                <div class="metric-value" style="color: #ec4899;">{report['style_metrics']['excl_density']}%</div>
            </div>
            """, unsafe_allow_html=True)
    
    with out_col2:
        # 4. Highlighted Text
        st.markdown("<h3 style='margin-bottom: 0.5rem;'>Explainable Word Highlights</h3>", unsafe_allow_html=True)
        st.markdown(
            "Linguistic keywords are color-coded based on local impact. "
            "<span style='color:#34d399;font-weight:600;'>Green</span> words support credibility, "
            "while <span style='color:#f87171;font-weight:600;'>Red</span> words suggest deceptive styling. "
            "Hover over highlighted words to see their exact importance impact score.",
            unsafe_allow_html=True
        )
        
        # Render HTML text inside Streamlit styled panel container
        st.markdown(
            f"<div style='background-color:#1a0d26; border: 1px solid rgba(255, 158, 0, 0.12); "
            f"border-radius:8px; padding:1.25rem; max-height: 400px; overflow-y: auto; "
            f"font-size: 0.95rem; line-height: 1.6; color:#e0e0e0; box-shadow: inset 0 2px 8px rgba(0,0,0,0.4);'>"
            f"{report['highlighted_html']}</div>",
            unsafe_allow_html=True
        )
        
        # 5. Explanations Points
        st.markdown("<h3 style='margin-top: 1.5rem; margin-bottom: 0.5rem;'>Attribution Summary Points</h3>", unsafe_allow_html=True)
        for point in report["explanations"]:
            st.markdown(f"- {point}")
