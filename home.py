# Home.py
import streamlit as st
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "src"))

# Import backend components
from streamlit_app.utils.backend_connector import BackendConnector
from streamlit_app.components.sidebar import render_sidebar
import config

# Page configuration
st.set_page_config(
    page_title="Drug Detection System",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #ff6b6b;
    }
    .detection-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #28a745;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Initialize backend connector
    backend = BackendConnector()
    
    # Render sidebar
    render_sidebar()
    
    # Main header
    st.markdown('<h1 class="main-header">🚨 Drug Detection System</h1>', unsafe_allow_html=True)
    
    # Introduction
    st.markdown("""
    ### Welcome to the AI-Powered Drug Detection System
    
    This system uses advanced machine learning and natural language processing to detect drug-related content 
    in text messages, including slang terms, emojis, and suspicious patterns.
    """)
    
    # Quick detection demo
    st.markdown("---")
    st.subheader("🔍 Quick Detection Test")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        test_text = st.text_area(
            "Enter text to analyze:",
            placeholder="Type a message to test the detection system...",
            height=100
        )
        
        if st.button("🔎 Analyze Text", type="primary"):
            if test_text:
                with st.spinner("Analyzing..."):
                    result = backend.detect_text(test_text)
                    
                # Display results
                if result['detected']:
                    st.markdown(f"""
                    <div class="detection-card">
                        <h4>🚨 DETECTION ALERT</h4>
                        <p><strong>Risk Level:</strong> <span style="color: {'red' if result['risk_level'] == 'high' else 'orange' if result['risk_level'] == 'medium' else 'green'}">{result['risk_level'].upper()}</span></p>
                        <p><strong>Confidence:</strong> {result['confidence_score']:.1%}</p>
                        <p><strong>Method:</strong> {result['detection_method']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show matches
                    if result.get('rule_based', {}).get('slang_matches'):
                        st.write("**🗣️ Slang Terms Found:**")
                        for match in result['rule_based']['slang_matches']:
                            st.badge(f"{match['term']} ({match['category']})", type="secondary")
                    
                    if result.get('rule_based', {}).get('emoji_matches'):
                        st.write("**😀 Drug Emojis Found:**")
                        for match in result['rule_based']['emoji_matches']:
                            st.write(f"- {match['emoji']} → {', '.join(match['meanings'])}")
                else:
                    st.success("✅ No drug-related content detected")
            else:
                st.warning("Please enter some text to analyze")
    
    with col2:
        st.info("""
        **Detection Features:**
        - 🗣️ Drug slang detection
        - 😀 Emoji analysis
        - 💰 Price pattern recognition
        - 📍 Location indicators
        - 🤖 ML-enhanced accuracy
        """)
    
    # System statistics
    st.markdown("---")
    st.subheader("📊 System Overview")
    
    # Get system stats
    stats = backend.get_system_stats()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Messages Analyzed",
            f"{stats.get('total_messages', 0):,}",
            delta=f"+{stats.get('recent_messages', 0)} today"
        )
    
    with col2:
        st.metric(
            "Detections Made",
            f"{stats.get('total_detections', 0):,}",
            delta=f"{stats.get('detection_rate', 0):.1%} rate"
        )
    
    with col3:
        st.metric(
            "ML Models Trained",
            stats.get('trained_models', 0),
            delta="Ready" if stats.get('ml_available') else "Not Available"
        )
    
    with col4:
        st.metric(
            "Drug Categories",
            stats.get('drug_categories', 0),
            delta=f"{stats.get('total_terms', 0)} terms"
        )
    
    # Recent activity chart
    if stats.get('recent_activity'):
        st.markdown("---")
        st.subheader("📈 Recent Detection Activity")
        
        activity_df = pd.DataFrame(stats['recent_activity'])
        
        fig = px.line(
            activity_df, 
            x='date', 
            y='detections',
            title="Daily Detection Count (Last 7 Days)",
            color_discrete_sequence=['#ff6b6b']
        )
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Number of Detections",
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Navigation suggestions
    st.markdown("---")
    st.subheader("🧭 Navigation Guide")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        ### 🔍 Detection
        - Test individual messages
        - Batch text analysis
        - Real-time detection
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Analytics
        - Detection trends
        - Risk analysis
        - Performance metrics
        """)
    
    with col3:
        st.markdown("""
        ### 🤖 Training
        - ML model training
        - Performance evaluation
        - Model comparison
        """)
    
    with col4:
        st.markdown("""
        ### 📱 Scraping
        - Telegram data collection
        - Data preprocessing
        - Export functionality
        """)

if __name__ == "__main__":
    main()
