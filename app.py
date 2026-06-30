"""
PhishGuard AI — Streamlit Web Application
Launch with: streamlit run app.py
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
[data-testid="stAppViewContainer"] { background-color: #0a0e17; }
[data-testid="stSidebar"]          { background-color: #0f1521; border-right: 1px solid #1e2d45; }
[data-testid="stHeader"]           { background: transparent; }
section[data-testid="stSidebar"] > div { padding-top: 1.5rem; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]  { gap: 6px; background: #0f1521; padding: 6px; border-radius: 10px; }
.stTabs [data-baseweb="tab"]       { background: transparent; border-radius: 8px; color: #8b949e;
                                     padding: 8px 20px; font-weight: 600; font-size: 0.9rem; }
.stTabs [aria-selected="true"]     { background: #1c2d45 !important; color: #4a9eff !important;
                                     border-bottom: 2px solid #4a9eff !important; }

/* ── Hero header ── */
.hero {
    background: linear-gradient(135deg, #0f1521 0%, #1a2744 50%, #0f1521 100%);
    border: 1px solid #1e3a5f; border-radius: 16px;
    padding: 28px 36px; margin-bottom: 24px;
    display: flex; align-items: center; gap: 20px;
}

/* ── Verdict cards ── */
.threat-card {
    padding: 22px 32px; border-radius: 14px; text-align: center;
    font-size: 1.55rem; font-weight: 800; letter-spacing: .5px; margin: 12px 0;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
}
.threat-phishing {
    background: linear-gradient(135deg, #7b0d0d, #c0392b, #e74c3c);
    color: #fff; border: 1px solid #e74c3c55;
    box-shadow: 0 4px 30px rgba(231,76,60,0.35);
}
.threat-safe {
    background: linear-gradient(135deg, #0a3320, #1a7a4a, #27ae60);
    color: #fff; border: 1px solid #27ae6055;
    box-shadow: 0 4px 30px rgba(39,174,96,0.35);
}

/* ── Stat cards ── */
.stat-card {
    background: #0f1521; border: 1px solid #1e3a5f; border-radius: 12px;
    padding: 16px 20px; text-align: center;
}
.stat-value { font-size: 1.8rem; font-weight: 800; color: #4a9eff; line-height: 1; }
.stat-label { font-size: 0.75rem; color: #8b949e; margin-top: 4px; text-transform: uppercase; letter-spacing: .5px; }

/* ── Signal row ── */
.signal-row {
    background: #0f1521; border: 1px solid #1e2d45; border-radius: 10px;
    padding: 14px 18px; margin: 6px 0;
    display: flex; align-items: center; justify-content: space-between;
}
.signal-name  { font-size: 0.85rem; color: #c9d1d9; font-weight: 600; }
.signal-score { font-size: 1.1rem; font-weight: 800; }

/* ── Badge ── */
.badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 700; margin: 3px;
}

/* ── Section header ── */
.section-title {
    font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 1.5px; color: #4a9eff; margin: 18px 0 10px;
    border-left: 3px solid #4a9eff; padding-left: 10px;
}

/* ── Input area ── */
textarea { background: #0f1521 !important; border-color: #1e3a5f !important; color: #e6edf3 !important; }
.stTextInput input { background: #0f1521 !important; border-color: #1e3a5f !important; color: #e6edf3 !important; }

/* ── Buttons ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #1a4a8a, #2563eb);
    border: none; border-radius: 8px; font-weight: 700;
    letter-spacing: .5px; padding: 10px;
    box-shadow: 0 2px 12px rgba(37,99,235,0.4);
    transition: all .2s;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 4px 20px rgba(37,99,235,0.6); transform: translateY(-1px);
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border: 1px solid #1e3a5f; border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR = 'models'

SAMPLE_EMAILS = {
    "📧 Load Sample Email": "",
    "🚨 Phishing — PayPal": (
        "Dear Valued Customer,\n\n"
        "Your PayPal account has been SUSPENDED due to suspicious activity. "
        "You must verify your identity IMMEDIATELY to restore access.\n\n"
        "Click the link below to verify within 24 HOURS or your account will be permanently closed:\n"
        "http://paypal-security-verify.xyz/confirm-account\n\n"
        "URGENT — Do not ignore this notice.\n"
        "- PayPal Security Team"
    ),
    "🚨 Phishing — Bank Alert": (
        "ALERT: Unauthorized Access Detected\n\n"
        "Chase Bank Security Alert\n"
        "We have detected SUSPICIOUS ACTIVITY on your account. "
        "Your account has been temporarily LOCKED for your protection.\n\n"
        "VERIFY YOUR ACCOUNT IMMEDIATELY: http://chase-banking-update.net/verify\n"
        "Provide: Account #, SSN, Password\n\n"
        "DEADLINE: 48 HOURS or permanent suspension.\n"
        "Contact our fraud team immediately!"
    ),
    "✅ Legitimate — Work Email": (
        "Hi Sarah,\n\n"
        "I hope you're having a great week. I wanted to follow up on the Q3 report "
        "we discussed in yesterday's meeting. I've attached the updated spreadsheet with "
        "the latest figures from the finance team.\n\n"
        "Could you review it and let me know if the projections look accurate before "
        "our presentation on Thursday?\n\n"
        "Thanks,\nMichael"
    ),
    "✅ Legitimate — Amazon": (
        "Hello,\n\n"
        "Your Amazon order #112-4567890-1234567 has been shipped!\n\n"
        "Estimated delivery: Friday, May 10\n"
        "Carrier: UPS | Tracking: 1Z999AA10123456784\n\n"
        "Track your package at amazon.com/orders.\n\n"
        "Thank you for shopping with Amazon!"
    ),
}

SAMPLE_URLS = {
    "🔗 Load Sample URL": "",
    "🚨 Suspicious": "http://paypal-secure-verify.xyz/confirm-account?user=john&redirect=verify",
    "🚨 IP-based": "http://192.168.1.1/banking/login?session=abc123",
    "✅ Legitimate — GitHub": "https://github.com/features/actions",
    "✅ Legitimate — Amazon": "https://www.amazon.com/gp/cart/view.html",
}

# ─── Model Loading ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_baseline_model():
    path = os.path.join(MODELS_DIR, 'best_baseline_model.pkl')
    if os.path.exists(path):
        import joblib
        return joblib.load(path)
    return None

@st.cache_resource(show_spinner=False)
def load_lr_model():
    """Always load LR pipeline for SHAP word contributions (needs coef_)."""
    import joblib
    path = os.path.join(MODELS_DIR, 'logistic_regression_pipeline.pkl')
    if os.path.exists(path):
        return joblib.load(path)
    return load_baseline_model()

@st.cache_resource(show_spinner=False)
def load_distilbert():
    path = os.path.join(MODELS_DIR, 'distilbert_phishing')
    if os.path.exists(path):
        try:
            import torch
            from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
            tok = DistilBertTokenizerFast.from_pretrained(path)
            model = DistilBertForSequenceClassification.from_pretrained(path)
            model.eval()
            return model, tok
        except Exception as e:
            return None, None
    return None, None

@st.cache_data(show_spinner=False)
def load_metrics():
    for fname in ['all_metrics.json', 'baseline_metrics.json']:
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return {}

@st.cache_data(show_spinner=False)
def load_shap_features():
    path = os.path.join(MODELS_DIR, 'shap_top_features.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

# ─── Prediction Functions ─────────────────────────────────────────────────────
def predict_email(text: str, use_distilbert: bool = False) -> tuple:
    from src.preprocess import clean_email_text

    cleaned = clean_email_text(text)

    if use_distilbert:
        model, tok = load_distilbert()
        if model is not None:
            import torch
            inputs = tok(cleaned, return_tensors='pt', truncation=True, max_length=256, padding=True)
            with torch.no_grad():
                logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].numpy()
            return int(probs[1] >= 0.5), float(probs[1]), 'DistilBERT'

    clf = load_baseline_model()
    if clf is not None:
        prob = float(clf.predict_proba([cleaned])[0][1])
        return int(prob >= 0.5), prob, 'Logistic Regression'

    return None, None, None

def get_word_contributions(text: str) -> list:
    from src.preprocess import clean_email_text
    from src.explainability import get_word_contributions as _gwc

    clf = load_lr_model()
    if clf is None:
        return []
    return _gwc(clf, clean_email_text(text))

def get_social_signals(text: str) -> dict:
    from src.preprocess import extract_social_engineering_features
    return extract_social_engineering_features(text)

def get_suspicious_phrases(text: str) -> list:
    from src.explainability import highlight_suspicious_phrases
    return highlight_suspicious_phrases(text)

# ─── Visualization Functions ──────────────────────────────────────────────────
def prediction_card(label: int, prob: float, model_name: str):
    pct = round(prob * 100, 1)
    if label == 1:
        css_class = "threat-phishing"
        verdict = "⚠️ PHISHING DETECTED"
    else:
        css_class = "threat-safe"
        verdict = "✅ LEGITIMATE EMAIL"

    st.markdown(
        f'<div class="threat-card {css_class}">{verdict}<br>'
        f'<span style="font-size:1rem;font-weight:400;">Confidence: {pct}% | Model: {model_name}</span></div>',
        unsafe_allow_html=True
    )

def risk_gauge(prob: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        title={'text': "Phishing Risk", 'font': {'size': 14, 'color': 'white'}},
        number={'suffix': '%', 'font': {'size': 24, 'color': 'white'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': 'white'},
            'bar': {'color': "#ac706a" if prob > 0.5 else '#27ae60'},
            'steps': [
                {'range': [0, 40], 'color': "#87ba98"},
                {'range': [40, 70], 'color': '#7a6a00'},
                {'range': [70, 100], 'color': "#c29393"},
            ],
            'threshold': {'line': {'color': 'white', 'width': 2}, 'thickness': 0.75, 'value': 50},
        }
    ))
    fig.update_layout(height=200, margin=dict(t=40, b=10, l=20, r=20),
                      paper_bgcolor='rgba(0,0,0,0)', font_color='white')
    return fig

def word_contribution_chart(contributions: list):
    if not contributions:
        return None

    top = contributions[:15]
    words = [w for w, _ in top]
    scores = [s for _, s in top]
    colors = ['#e74c3c' if s > 0 else '#27ae60' for s in scores]

    fig = go.Figure(go.Bar(
        x=scores, y=words, orientation='h',
        marker_color=colors,
        text=[f"{s:+.3f}" for s in scores],
        textposition='outside',
        textfont={'color': 'white', 'size': 9},
    ))
    fig.update_layout(
        title=dict(text="🔍 Word-Level Indicators (SHAP-Style)", font=dict(color='white', size=12)),
        xaxis=dict(title="Contribution Score", color='white', gridcolor='#333'),
        yaxis=dict(color='white', autorange='reversed'),
        template='plotly_dark', height=max(300, len(top) * 24),
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor='rgba(13,17,23,0.8)',
        plot_bgcolor='rgba(13,17,23,0.8)',
    )
    return fig

def url_features_chart(features: dict, pred: int, prob: float):
    important = ['url_length', 'num_dots', 'num_hyphens', 'has_ip_address',
                 'subdomain_depth', 'suspicious_keyword_count', 'has_https', 'num_at']
    labels = [k.replace('_', ' ').title() for k in important]
    values = [features.get(k, 0) for k in important]

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=['#e74c3c' if (k in ['has_ip_address', 'suspicious_keyword_count', 'num_at'] and v > 0)
                      else '#4a9eff' for k, v in zip(important, values)],
        text=values, textposition='outside', textfont={'color': 'white'},
    ))
    fig.update_layout(
        title=dict(text="URL Feature Analysis", font=dict(color='white', size=12)),
        xaxis=dict(tickangle=-30, color='white'),
        yaxis=dict(color='white', gridcolor='#333'),
        template='plotly_dark', height=300,
        margin=dict(t=40, b=80, l=20, r=20),
        paper_bgcolor='rgba(13,17,23,0.8)',
        plot_bgcolor='rgba(13,17,23,0.8)',
    )
    return fig

# ─── Page: Email Analyzer ─────────────────────────────────────────────────────
def page_email_analyzer():
    st.subheader("📧 Email / Message Analyzer")

    col_left, col_right = st.columns([2, 1])

    with col_right:
        use_distilbert = st.checkbox(
            "Use DistilBERT",
            value=False,
            help="Fine-tuned transformer (slower but more accurate)"
        )

    with col_left:
        sample_choice = st.selectbox("Load sample:", list(SAMPLE_EMAILS.keys()))

    default_text = SAMPLE_EMAILS.get(sample_choice, "")
    email_input = st.text_area(
        "Email content:",
        value=default_text,
        height=180,
        placeholder="Paste email body here...",
        label_visibility="collapsed"
    )

    if st.button("🔍 Analyze", type="primary", use_container_width=True, key="email_analyze"):
        if not email_input.strip():
            st.warning("Please enter or select an email to analyze.")
            return

        with st.spinner("Analyzing..."):
            label, prob, model_name = predict_email(email_input, use_distilbert)

            if label is None:
                st.error("No trained model found. Run `python train.py --skip-distilbert` first.")
                return

            prediction_card(label, prob, model_name)

            col1, col2, col3 = st.columns([1, 1, 1])

            with col1:
                st.plotly_chart(risk_gauge(prob), use_container_width=True)

            with col2:
                signals = get_social_signals(email_input)
                st.markdown("<div class='section-title'>Social Engineering Signals</div>",
                            unsafe_allow_html=True)
                signal_defs = [
                    ("⚡", "Urgency",        'urgency_score',   "#e74c3c"),
                    ("👤", "Authority",      'authority_score', "#9b59b6"),
                    ("😨", "Fear",           'fear_score',      "#e67e22"),
                    ("👉", "Action Request", 'action_score',    "#f39c12"),
                ]
                for icon, name, key, color in signal_defs:
                    score   = signals[key]
                    bar_pct = min(score * 25, 100)
                    bg      = color if score > 0 else "#6290CD"
                    st.markdown(
                        f"<div style='background:#0f1521;border:1px solid #1e2d45;border-radius:9px;"
                        f"padding:10px 14px;margin:5px 0'>"
                        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:6px'>"
                        f"<span style='color:#c9d1d9;font-size:.82rem;font-weight:600'>{icon} {name}</span>"
                        f"<span style='background:{bg}33;color:{bg if score>0 else '#4a9eff'};font-weight:800;"
                        f"font-size:.85rem;padding:1px 8px;border-radius:10px;border:1px solid {bg}55'>{score}</span>"
                        f"</div>"
                        f"<div style='background:#1e2d45;border-radius:4px;height:5px'>"
                        f"<div style='background:{bg};width:{bar_pct}%;height:5px;border-radius:4px;"
                        f"transition:width .4s'></div></div></div>",
                        unsafe_allow_html=True
                    )

            with col3:
                phrases = get_suspicious_phrases(email_input)
                st.markdown("<div class='section-title'>Suspicious Phrases</div>",
                            unsafe_allow_html=True)
                if phrases:
                    for p in phrases[:10]:
                        st.markdown(
                            f"<span class='badge' style='background:{p['color']}18;"
                            f"border:1px solid {p['color']}66;color:{p['color']}'>"
                            f"{p['category']}: <b>{p['phrase']}</b></span>",
                            unsafe_allow_html=True
                        )
                else:
                    st.markdown(
                        "<div style='background:#0a3320;border:1px solid #27ae6055;border-radius:8px;"
                        "padding:12px;color:#27ae60;font-size:.85rem;text-align:center'>"
                        "✅ No suspicious phrases detected</div>",
                        unsafe_allow_html=True
                    )

            contributions = get_word_contributions(email_input)
            if contributions:
                fig = word_contribution_chart(contributions)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("🔴 Red = pushes toward phishing. 🟢 Green = reduces phishing score. "
                               "Computed as TF-IDF weight × LR coefficient (SHAP-equivalent for linear models).")

# ─── Page: URL Analyzer ───────────────────────────────────────────────────────
def page_url_analyzer():
    st.subheader("URL / Link Analyzer")

    sample_choice = st.selectbox("Load sample:", list(SAMPLE_URLS.keys()), key="url_sample")

    default_url = SAMPLE_URLS.get(sample_choice, "")
    url_input = st.text_input(
        "URL:",
        value=default_url,
        placeholder="https://example.com",
        label_visibility="collapsed"
    )

    if st.button("🔍 Analyze", type="primary", use_container_width=True, key="url_analyze"):
        if not url_input.strip():
            st.warning("Please enter a URL.")
            return

        with st.spinner("Analyzing..."):
            from src.url_classifier import predict_url, extract_url_features
            label, prob = predict_url(url_input, MODELS_DIR)
            features = extract_url_features(url_input)

            pct = round(prob * 100, 1)
            if label == 1:
                st.markdown(f'<div class="threat-card threat-phishing">⚠️ PHISHING URL<br>'
                           f'<span style="font-size:0.9rem;">Risk: {pct}%</span></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="threat-card threat-safe">✅ LIKELY SAFE<br>'
                           f'<span style="font-size:0.9rem;">Risk: {pct}%</span></div>', unsafe_allow_html=True)

            col1, col2 = st.columns([1, 1])
            with col1:
                st.plotly_chart(risk_gauge(prob), use_container_width=True)
            with col2:
                st.markdown("**Risk Factors**")
                for name, val, risky in [
                    ("IP Address", features['has_ip_address'], features['has_ip_address']),
                    ("No HTTPS", 1 - features['has_https'], not features['has_https']),
                    ("Suspicious Words", features['suspicious_keyword_count'], features['suspicious_keyword_count'] > 1),
                    ("Many Subdomains", int(features['subdomain_depth'] > 3), features['subdomain_depth'] > 3),
                    ("Long URL", int(features['url_length'] > 100), features['url_length'] > 100),
                ]:
                    icon = "🔴" if (val and risky) else "🟢"
                    st.markdown(f"{icon} **{name}**: `{val}`")

            st.plotly_chart(url_features_chart(features, label, prob), use_container_width=True)

# ─── Page: Model Performance ──────────────────────────────────────────────────
def page_model_performance():
    metrics = load_metrics()
    if not metrics:
        st.info("No trained models. Run: `python train.py --skip-distilbert`")
        return

    # ── Top stat row ──────────────────────────────────────────────────────────
    valid = {k: v for k, v in metrics.items() if isinstance(v, dict) and 'f1' in v}
    if valid:
        best_name = max(valid, key=lambda k: valid[k]['f1'])
        best      = valid[best_name]
        cols      = st.columns(len(valid))
        for i, (name, m) in enumerate(valid.items()):
            highlight = name == best_name
            border    = "2px solid #4a9eff" if highlight else "1px solid #1e3a5f"
            cols[i].markdown(
                f"<div style='background:#0f1521;border:{border};border-radius:12px;"
                f"padding:16px;text-align:center'>"
                f"<div style='font-size:.7rem;text-transform:uppercase;letter-spacing:1px;"
                f"color:{'#4a9eff' if highlight else '#8b949e'};font-weight:700;margin-bottom:8px'>"
                f"{'⭐ ' if highlight else ''}{name}</div>"
                f"<div style='font-size:1.9rem;font-weight:900;color:#e6edf3'>{m['f1']}</div>"
                f"<div style='font-size:.72rem;color:#8b949e;margin-top:2px'>F1-Score</div>"
                f"<div style='font-size:1.1rem;font-weight:700;color:#4a9eff;margin-top:6px'>{m.get('roc_auc','')}</div>"
                f"<div style='font-size:.72rem;color:#8b949e'>ROC-AUC</div>"
                f"</div>",
                unsafe_allow_html=True
            )
        st.markdown("<br>", unsafe_allow_html=True)

    rows = []
    for model_name, m in metrics.items():
        if isinstance(m, dict) and 'accuracy' in m:
            rows.append({
                'Model':     model_name,
                'Accuracy':  f"{m.get('accuracy', 0):.4f}",
                'Precision': f"{m.get('precision', 0):.4f}",
                'Recall':    f"{m.get('recall', 0):.4f}",
                'F1-Score':  f"{m.get('f1', 0):.4f}",
                'ROC-AUC':   f"{m.get('roc_auc', 0):.4f}",
            })

    if rows:
        st.markdown("<div class='section-title'>Full Metrics Table</div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows).set_index('Model'), use_container_width=True)

        palette = {'accuracy':'#4a9eff','precision':'#27ae60','recall':'#f39c12',
                   'f1':'#9b59b6','roc_auc':'#e74c3c'}
        fig = go.Figure()
        for key, color in palette.items():
            fig.add_trace(go.Bar(
                name=key.upper().replace('_','-'),
                x=[r['Model'] for r in rows],
                y=[float(metrics[r['Model']].get(key, 0)) for r in rows],
                marker_color=color, marker_line_width=0,
            ))
        fig.update_layout(
            barmode='group', template='plotly_dark', height=360,
            title=dict(text="Model Comparison", font=dict(color='#e6edf3', size=14)),
            xaxis=dict(color='#8b949e', gridcolor='#1e2d45'),
            yaxis=dict(color='#8b949e', range=[0,1.05], gridcolor='#1e2d45'),
            legend=dict(font=dict(color='#c9d1d9'), bgcolor='rgba(0,0,0,0)'),
            plot_bgcolor='#0a0e17', paper_bgcolor='#0a0e17',
            margin=dict(t=40,b=20,l=20,r=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Confusion matrices ────────────────────────────────────────────────────
    cm_models = [(n, m) for n, m in metrics.items()
                 if isinstance(m, dict) and 'confusion_matrix' in m]
    if cm_models:
        st.markdown("### Confusion Matrices")
        cols = st.columns(min(3, len(cm_models)))
        for i, (name, m) in enumerate(cm_models):
            cm  = np.array(m['confusion_matrix'])
            fig = px.imshow(
                cm,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Legitimate', 'Phishing'], y=['Legitimate', 'Phishing'],
                text_auto=True, color_continuous_scale='RdYlGn', title=name,
            )
            fig.update_layout(template='plotly_dark', height=270,
                              margin=dict(t=50, b=10, l=10, r=10),
                              paper_bgcolor='rgba(13,17,23,0.8)')
            cols[i % len(cols)].plotly_chart(fig, use_container_width=True)

    # ── DistilBERT training history ───────────────────────────────────────────
    history = metrics.get('DistilBERT', {}).get('training_history', [])
    if history:
        st.markdown("### DistilBERT Training History")
        df_h = pd.DataFrame(history)
        fig_h = go.Figure()
        for col, color in [('f1', '#9b59b6'), ('auc', '#e74c3c'), ('loss', '#f39c12')]:
            if col in df_h.columns:
                fig_h.add_trace(go.Scatter(
                    x=df_h['epoch'], y=df_h[col],
                    mode='lines+markers', name=col.upper(),
                    line=dict(color=color, width=2),
                ))
        fig_h.update_layout(
            title=dict(text="F1 / AUC / Loss per Epoch", font=dict(color='white', size=13)),
            xaxis=dict(title="Epoch", color='white'),
            yaxis=dict(color='white', gridcolor='#333'),
            legend=dict(font=dict(color='white')),
            template='plotly_dark', height=300,
            paper_bgcolor='rgba(13,17,23,0.8)', plot_bgcolor='rgba(13,17,23,0.8)',
        )
        st.plotly_chart(fig_h, use_container_width=True)

    shap_features = load_shap_features()
    if shap_features:
        st.markdown("### 🔍 Top Phishing Indicator Words (SHAP)")
        items = sorted(shap_features.items(), key=lambda x: x[1], reverse=True)[:20]
        words, values = zip(*items)
        fig = go.Figure(go.Bar(
            x=list(values), y=list(words), orientation='h',
            marker_color='#e74c3c',
            text=[f"{v:.4f}" for v in values],
            textposition='outside', textfont={'color': 'white'},
        ))
        fig.update_layout(template='plotly_dark', height=480,
                         title=dict(text="Mean |SHAP Value| — Global Feature Importance",
                                    font=dict(color='white', size=12)),
                         xaxis=dict(title="Importance", color='white', gridcolor='#333'),
                         yaxis=dict(color='white', autorange='reversed'),
                         margin=dict(l=20, r=60, t=40, b=20),
                         paper_bgcolor='rgba(13,17,23,0.8)', plot_bgcolor='rgba(13,17,23,0.8)')
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Computed using SHAP LinearExplainer on 500 test samples with the best baseline model.")

# ─── Sidebar ──────────────────────────────────────────────────────────────────
def sidebar():
    st.sidebar.markdown("""
    <div style='text-align:center;padding:16px 8px 20px'>
      <div style='font-size:3rem;line-height:1'>🛡️</div>
      <div style='font-size:1.3rem;font-weight:900;color:#4a9eff;margin-top:8px;letter-spacing:.5px'>
        PhishGuard AI
      </div>
      <div style='font-size:0.7rem;color:#4a9eff88;margin-top:4px;text-transform:uppercase;letter-spacing:1.5px'>
        Security Intelligence
      </div>
    </div>
    """, unsafe_allow_html=True)

    baseline   = load_baseline_model()
    bert_model, _ = load_distilbert()
    metrics    = load_metrics()

    # Model status cards
    def status_card(name, ready, detail=""):
        color  = "#86dfab" if ready else "#f39c12"
        icon   = "●" if ready else "○"
        status = "Ready" if ready else "Not trained"
        st.sidebar.markdown(
            f"<div style='background:#0f1521;border:1px solid #1e3a5f;border-radius:8px;"
            f"padding:10px 14px;margin:4px 0;display:flex;align-items:center;gap:10px'>"
            f"<span style='color:{color};font-size:1.1rem'>{icon}</span>"
            f"<div><div style='color:#e6edf3;font-size:.82rem;font-weight:600'>{name}</div>"
            f"<div style='color:{color};font-size:.72rem'>{status}{detail}</div></div></div>",
            unsafe_allow_html=True
        )

    st.sidebar.markdown(
        "<div style='font-size:.72rem;font-weight:700;text-transform:uppercase;"
        "letter-spacing:1.5px;color:#4a9eff;padding:12px 0 6px;border-top:1px solid #1e3a5f'>"
        "Model Status</div>", unsafe_allow_html=True
    )

    best_f1 = f"  ·  F1 {metrics.get('SVM (Linear)', {}).get('f1','')}" if metrics else ""
    status_card("Baseline (SVM)", baseline, best_f1)
    status_card("DistilBERT",     bool(bert_model),
                f"  ·  F1 {metrics.get('DistilBERT',{}).get('f1','')}" if metrics.get('DistilBERT') else "  ·  optional")

    if not baseline:
        st.sidebar.warning("Run training first:\n```\npython train.py --skip-distilbert\n```")

    st.sidebar.markdown("""
    <div style='margin-top:24px;padding-top:16px;border-top:1px solid #1e3a5f'>
      <div style='font-size:.72rem;font-weight:700;text-transform:uppercase;
                  letter-spacing:1.5px;color:#4a9eff;margin-bottom:10px'>Team</div>
      <div style='font-size:.78rem;color:#8b949e;line-height:1.8'>
        Mahnoor Rauf &nbsp;·&nbsp; 23L-2571<br>
        Maryam Tariq &nbsp;·&nbsp; 23L-2585<br>
        Rabail Fatima &nbsp;·&nbsp; 23L-2588<br>
        <span style='color:#4a9eff55'>Spring 2026</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    sidebar()

    metrics = load_metrics()
    best    = metrics.get('SVM (Linear)', {})
    bert    = metrics.get('DistilBERT', {})

    st.markdown(f"""
    <div class="hero">
      <span style='font-size:3.2rem'>🛡️</span>
      <div style='flex:1'>
        <div style='font-size:1.9rem;font-weight:900;color:#e6edf3;line-height:1'>PhishGuard AI</div>
        <div style='color:#8b949e;font-size:.85rem;margin-top:4px'>
          AI-Based Phishing &amp; Social Engineering Detector &nbsp;·&nbsp; Spring 2026
        </div>
      </div>
      <div style='display:flex;gap:16px'>
        <div class="stat-card">
          <div class="stat-value">{best.get('f1','—')}</div>
          <div class="stat-label">Best F1</div>
        </div>
        <div class="stat-card">
          <div class="stat-value">{best.get('roc_auc','—')}</div>
          <div class="stat-label">ROC-AUC</div>
        </div>
        <div class="stat-card">
          <div class="stat-value" style='font-size:1.4rem'>18K</div>
          <div class="stat-label">Emails Trained</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📧 Email Analyzer", "🔗 URL Analyzer", "📊 Model Performance"])

    with tab1:
        page_email_analyzer()
    with tab2:
        page_url_analyzer()
    with tab3:
        page_model_performance()

if __name__ == '__main__':
    main()
