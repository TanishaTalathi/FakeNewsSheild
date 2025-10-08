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
    
    # Create tabs for different analysis modes
    tab1, tab2 = st.tabs(["📝 Single Analysis", "📊 Batch Analysis"])
    
    with tab1:
        single_analysis(detector)
    
    with tab2:
        batch_analysis(detector)
    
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

def single_analysis(detector):
    """Single headline analysis interface"""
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

def batch_analysis(detector):
    """Batch headline analysis with CSV upload"""
    st.header("📊 Batch Analysis - Upload CSV")
    
    # Instructions
    st.markdown("""
    Upload a CSV file with news headlines to analyze multiple items at once.
    
    **CSV Format Requirements:**
    - Must contain a column named `text` or `headline` with the news headlines
    - Optional: Include a `label` column if you have ground truth labels (REAL/FAKE)
    """)
    
    # File uploader
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            # Read CSV file
            df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ File uploaded successfully! Found {len(df)} headlines.")
            
            # Identify the text column
            text_column = None
            if 'text' in df.columns:
                text_column = 'text'
            elif 'headline' in df.columns:
                text_column = 'headline'
            else:
                st.error("❌ CSV must contain a 'text' or 'headline' column")
                return
            
            # Show preview
            st.subheader("📋 Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Analyze button
            if st.button("🧠 Analyze All Headlines", type="primary"):
                with st.spinner(f"Analyzing {len(df)} headlines..."):
                    # Perform batch prediction
                    predictions = []
                    confidences = []
                    
                    progress_bar = st.progress(0)
                    for idx, text in enumerate(df[text_column]):
                        if pd.notna(text):
                            pred, conf = detector.predict(str(text))
                            predictions.append(pred)
                            confidences.append(conf)
                        else:
                            predictions.append("UNKNOWN")
                            confidences.append(0.0)
                        
                        # Update progress
                        progress_bar.progress((idx + 1) / len(df))
                    
                    # Add predictions to dataframe
                    df['prediction'] = predictions
                    df['confidence'] = confidences
                    
                    # Calculate statistics
                    fake_count = sum(1 for p in predictions if p == "FAKE")
                    real_count = sum(1 for p in predictions if p == "REAL")
                    valid_confidences = [c for c in confidences if c > 0]
                    avg_confidence = np.mean(valid_confidences) if valid_confidences else 0.0
                    
                    # Display statistics
                    st.subheader("📈 Analysis Results")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Headlines", len(df))
                    with col2:
                        st.metric("Predicted REAL", real_count)
                    with col3:
                        st.metric("Predicted FAKE", fake_count)
                    with col4:
                        st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
                    
                    # Pie chart of predictions
                    fig = px.pie(
                        values=[real_count, fake_count],
                        names=['REAL', 'FAKE'],
                        title="Prediction Distribution",
                        color_discrete_map={'REAL': 'green', 'FAKE': 'red'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show results table
                    st.subheader("📊 Detailed Results")
                    
                    # Add color coding
                    def highlight_prediction(row):
                        if row['prediction'] == 'REAL':
                            return ['background-color: #d4edda'] * len(row)
                        elif row['prediction'] == 'FAKE':
                            return ['background-color: #f8d7da'] * len(row)
                        else:
                            return [''] * len(row)
                    
                    styled_df = df.style.apply(highlight_prediction, axis=1)
                    st.dataframe(styled_df, use_container_width=True)
                    
                    # Download results
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="fake_news_predictions.csv",
                        mime="text/csv",
                    )
                    
                    # If ground truth labels exist, show accuracy
                    if 'label' in df.columns:
                        st.subheader("🎯 Accuracy Metrics")
                        
                        # Calculate accuracy
                        df_with_labels = df[df['label'].notna()]
                        if len(df_with_labels) > 0:
                            correct = sum(1 for _, row in df_with_labels.iterrows() 
                                        if str(row['label']).upper() == row['prediction'])
                            accuracy = (correct / len(df_with_labels)) * 100
                            
                            st.metric("Accuracy on Labeled Data", f"{accuracy:.2f}%")
                            st.info(f"Evaluated on {len(df_with_labels)} labeled headlines")
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.info("Please ensure your CSV file is properly formatted.")

if __name__ == "__main__":
    main()
