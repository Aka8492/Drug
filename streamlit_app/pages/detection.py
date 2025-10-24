# streamlit_app/components/sidebar.py
import streamlit as st
from datetime import datetime

def render_sidebar():
    """Render the application sidebar."""
    
    with st.sidebar:
        st.image("https://via.placeholder.com/200x100/ff6b6b/ffffff?text=Drug+Detection", use_column_width=True)
        
        st.markdown("---")
        
        # System status
        st.subheader("🔧 System Status")
        
        # Mock system health indicators
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Backend", "🟢 Online")
            st.metric("Models", "🟡 Partial")
        
        with col2:
            st.metric("Database", "🟢 Connected")
            st.metric("API", "🟢 Ready")
        
        st.markdown("---")
        
        # Quick stats
        st.subheader("📊 Quick Stats")
        st.info("""
        **Today's Activity:**
        - Messages Analyzed: 23
        - Detections Made: 4
        - Accuracy: 94.2%
        """)
        
        st.markdown("---")
        
        # Settings
        st.subheader("⚙️ Settings")
        
        confidence_threshold = st.slider(
            "Detection Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="Minimum confidence level for detections"
        )
        
        show_details = st.checkbox(
            "Show Detailed Results",
            value=True,
            help="Display detailed breakdown of detection results"
        )
        
        # Store settings in session state
        st.session_state.confidence_threshold = confidence_threshold
        st.session_state.show_details = show_details
        
        st.markdown("---")
        
        # Footer
        st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")
        
        if st.button("🔄 Refresh Data"):
            st.rerun()
