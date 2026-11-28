"""
Custom CSS and Healthcare UI Styling Components for Streamlit.
"""

HEALTHCARE_CSS = """
<style>
    /* Main Layout Aesthetics */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a365d;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4a5568;
        margin-bottom: 1.5rem;
    }
    
    /* Metric Cards */
    .metric-card {
        background-color: #f7fafc;
        border-left: 5px solid #2b6cb0;
        border-radius: 8px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        margin-bottom: 15px;
    }
    .metric-val {
        font-size: 2rem;
        font-weight: 700;
        color: #2b6cb0;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
    }

    /* Risk Badges */
    .risk-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.95rem;
        text-align: center;
    }
    .risk-high {
        background-color: #fed7d7;
        color: #9b2c2c;
        border: 1px solid #feb2b2;
    }
    .risk-moderate {
        background-color: #feebc8;
        color: #9c4221;
        border: 1px solid #fbd38d;
    }
    .risk-low {
        background-color: #c6f6d5;
        color: #22543d;
        border: 1px solid #9ae6b4;
    }

    /* Clinical Alert Cards */
    .clinical-alert-high {
        background-color: #fff5f5;
        border-left: 6px solid #e53e3e;
        border-radius: 8px;
        padding: 20px;
        margin: 15px 0;
    }
    .clinical-alert-mod {
        background-color: #fffaf0;
        border-left: 6px solid #dd6b20;
        border-radius: 8px;
        padding: 20px;
        margin: 15px 0;
    }
    .clinical-alert-low {
        background-color: #f0fff4;
        border-left: 6px solid #38a169;
        border-radius: 8px;
        padding: 20px;
        margin: 15px 0;
    }

    /* Form Container */
    .form-container {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 24px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        margin-bottom: 25px;
    }

    /* User Profile Chip */
    .user-chip {
        background-color: #ebf8ff;
        border: 1px solid #bee3f8;
        border-radius: 6px;
        padding: 10px 14px;
        margin-bottom: 15px;
        font-size: 0.88rem;
    }
</style>
"""


def render_metric_card(label: str, value: str, border_color: str = "#2b6cb0") -> str:
    """Returns HTML for a responsive healthcare metric card."""
    return f"""
    <div class="metric-card" style="border-left-color: {border_color};">
        <div class="metric-label">{label}</div>
        <div class="metric-val" style="color: {border_color};">{value}</div>
    </div>
    """


def render_risk_badge(risk_tier: str) -> str:
    """Returns HTML badge according to risk tier."""
    if risk_tier == "High Risk":
        return '<span class="risk-badge risk-high">⚠️ HIGH RISK</span>'
    elif risk_tier == "Moderate Risk":
        return '<span class="risk-badge risk-moderate">⚡ MODERATE RISK</span>'
    return '<span class="risk-badge risk-low">✅ LOW RISK</span>'
