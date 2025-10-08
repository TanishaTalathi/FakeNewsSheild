import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from model import FakeNewsDetector
from data import get_sample_headlines, load_training_data

# Page configuration
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="🔍",
    layout="wide"
)

# Initialize the model
@st.cache_resource
def load_model():
    """Load and train the fake news detection model"""
    detector = FakeNewsDetector()
    training_data = load_training_data()
    detector.train(training_data)
    return detector

def main():
    st.title("🔍 Fake News Detection System")
    st.markdown("### AI-Powered News Headline Analysis using Naïve Bayes")
    
    # Load model
    with st.spinner("Loading AI model..."):
        detector = load_model()
    
    # Sidebar with model information
    with st.sidebar:
        st.header("📊 Model Information")
        st.write("**Algorithm:** Multinomial Naïve Bayes")
        st.write("**Vectorization:** TF-IDF")
        st.write("**Training Accuracy:** {:.2f}%".format(detector.get_accuracy() * 100))
        
        st.header("📈 Model Metrics")
        confusion_matrix = detector.get_confusion_matrix()
        if confusion_matrix is not None:
            # Create confusion matrix heatmap
            fig = px.imshow(confusion_matrix, 
                          text_auto=True,
                          aspect="auto",
                          color_continuous_scale="Blues",
                          labels=dict(x="Predicted", y="Actual"),
                          x=['FAKE', 'REAL'],
                          y=['FAKE', 'REAL'])
            fig.update_layout(title="Confusion Matrix", height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🔎 Analyze News Headlines")
        
        # Text input for user headline
        user_headline = st.text_area(
            "Enter a news headline to analyze:",
            height=100,
            placeholder="Type or paste a news headline here..."
        )
        
        # Prediction button
        if st.button("🧠 Analyze Headline", type="primary"):
            if user_headline.strip():
                with st.spinner("Analyzing headline..."):
                    prediction, confidence = detector.predict(user_headline)
                    
                # Display results
                st.subheader("🎯 Analysis Results")
                
                if prediction == "REAL":
                    st.success(f"✅ **REAL NEWS** (Confidence: {confidence:.1f}%)")
                else:
                    st.error(f"❌ **FAKE NEWS** (Confidence: {confidence:.1f}%)")
                
                # Confidence meter
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = confidence,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Confidence Score"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkgreen" if prediction == "REAL" else "darkred"},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 80], 'color': "yellow"},
                            {'range': [80, 100], 'color': "lightgreen"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 90
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.warning("Please enter a headline to analyze!")
    
    with col2:
        st.header("📝 Sample Headlines")
        st.write("Try these sample headlines for quick testing:")
        
        sample_headlines = get_sample_headlines()
        
        for i, (headline, label) in enumerate(sample_headlines):
            # Create a button for each sample headline
            if st.button(f"📰 {headline[:50]}{'...' if len(headline) > 50 else ''}", key=f"sample_{i}"):
                # Set the headline in the text area
                st.session_state['sample_headline'] = headline
                st.rerun()
        
        # Check if a sample headline was selected
        if 'sample_headline' in st.session_state:
            user_headline = st.session_state['sample_headline']
            del st.session_state['sample_headline']  # Clear the state
            
            with st.spinner("Analyzing sample headline..."):
                prediction, confidence = detector.predict(user_headline)
            
            st.subheader("🎯 Sample Analysis")
            st.write(f"**Headline:** {user_headline}")
            
            if prediction == "REAL":
                st.success(f"✅ **REAL NEWS** (Confidence: {confidence:.1f}%)")
            else:
                st.error(f"❌ **FAKE NEWS** (Confidence: {confidence:.1f}%)")
    
    # Footer with additional information
    st.markdown("---")
    st.markdown("""
    **About this system:**
    - Uses Multinomial Naïve Bayes classifier for text classification
    - Features TF-IDF vectorization for text representation
    - Trained on a curated dataset of real and fake news headlines
    - Provides confidence scores for each prediction
    
    **Disclaimer:** This system is for educational purposes. Always verify news from multiple reliable sources.
    """)

if __name__ == "__main__":
    main()
