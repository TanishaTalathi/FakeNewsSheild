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

# Initialize the models
@st.cache_resource
def load_model(model_type='multinomial_nb'):
    """Load and train the fake news detection model"""
    detector = FakeNewsDetector(model_type=model_type)
    training_data = load_training_data()
    detector.train(training_data)
    return detector

@st.cache_resource
def load_both_models():
    """Load and train both models for comparison"""
    training_data = load_training_data()
    
    # Train Multinomial Naive Bayes
    nb_detector = FakeNewsDetector(model_type='multinomial_nb')
    nb_detector.train(training_data)
    
    # Train Passive Aggressive Classifier
    pa_detector = FakeNewsDetector(model_type='passive_aggressive')
    pa_detector.train(training_data)
    
    return nb_detector, pa_detector

def main():
    st.title("🔍 Fake News Detection System")
    st.markdown("### AI-Powered News Headline Analysis using Naïve Bayes")
    
    # Load model
    with st.spinner("Loading AI model..."):
        detector = load_model()
    
    # Sidebar with model information
    with st.sidebar:
        st.header("📊 Model Information")
        st.write(f"**Algorithm:** {detector.get_model_name()}")
        st.write("**Vectorization:** TF-IDF")
        
        st.markdown("---")
        st.subheader("📈 Performance Metrics")
        st.metric("Accuracy", f"{detector.get_accuracy() * 100:.2f}%")
        st.metric("Precision", f"{detector.get_precision() * 100:.2f}%")
        st.metric("Recall", f"{detector.get_recall() * 100:.2f}%")
        st.metric("F1 Score", f"{detector.get_f1_score() * 100:.2f}%")
        
        st.markdown("---")
        st.subheader("🔢 Confusion Matrix")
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
            fig.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0))
            st.plotly_chart(fig, use_container_width=True)
            
            # Calculate additional metrics from confusion matrix
            tn, fp, fn, tp = confusion_matrix.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            st.write(f"**True Positives:** {tp}")
            st.write(f"**True Negatives:** {tn}")
            st.write(f"**False Positives:** {fp}")
            st.write(f"**False Negatives:** {fn}")
            st.write(f"**Specificity:** {specificity * 100:.2f}%")
    
    # Create tabs for different analysis modes
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Single Analysis", "📊 Batch Analysis", "⚖️ Model Comparison", "🗂️ Custom Dataset"])
    
    with tab1:
        single_analysis(detector)
    
    with tab2:
        batch_analysis(detector)
    
    with tab3:
        model_comparison()
    
    with tab4:
        custom_dataset_training()
    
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
                    explanation = detector.explain_prediction(user_headline)
                    
                # Display results
                st.subheader("🎯 Analysis Results")
                
                prediction = explanation['prediction']
                confidence = explanation['confidence']
                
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
                
                # Show influential keywords
                st.subheader("🔑 Key Influential Words")
                st.write("These words had the most influence on the prediction:")
                
                influential_words = explanation['influential_words']
                if influential_words:
                    # Create a dataframe for display
                    words_df = pd.DataFrame([
                        {
                            'Word': w['word'],
                            'Influence Score': f"{w['combined_score']:.4f}",
                            'Direction': '🟢 REAL' if w['direction'] == 'REAL' else '🔴 FAKE'
                        }
                        for w in influential_words
                    ])
                    st.dataframe(words_df, use_container_width=True, hide_index=True)
                    
                    # Highlight keywords in original text
                    st.subheader("📝 Highlighted Text")
                    highlighted_text = user_headline
                    top_keywords = [w['word'] for w in influential_words[:5]]
                    
                    for keyword in top_keywords:
                        # Case-insensitive replacement with highlighting
                        import re
                        pattern = re.compile(re.escape(keyword), re.IGNORECASE)
                        highlighted_text = pattern.sub(f"**{keyword}**", highlighted_text)
                    
                    st.markdown(highlighted_text)
                else:
                    st.info("No significant keywords found in this text.")
                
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
                explanation = detector.explain_prediction(user_headline)
            
            st.subheader("🎯 Sample Analysis")
            st.write(f"**Headline:** {user_headline}")
            
            prediction = explanation['prediction']
            confidence = explanation['confidence']
            
            if prediction == "REAL":
                st.success(f"✅ **REAL NEWS** (Confidence: {confidence:.1f}%)")
            else:
                st.error(f"❌ **FAKE NEWS** (Confidence: {confidence:.1f}%)")
            
            # Show top keywords for sample
            influential_words = explanation['influential_words']
            if influential_words:
                st.write("**Top Keywords:**")
                keywords_str = ", ".join([f"**{w['word']}**" for w in influential_words[:5]])
                st.markdown(keywords_str)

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

def model_comparison():
    """Compare Multinomial NB and Passive Aggressive Classifier"""
    st.header("⚖️ Model Comparison")
    
    st.markdown("""
    Compare the performance of two different machine learning algorithms:
    - **Multinomial Naive Bayes**: Probabilistic classifier based on Bayes' theorem
    - **Passive Aggressive Classifier**: Online learning algorithm for large-scale learning
    """)
    
    # Load both models
    with st.spinner("Training both models for comparison..."):
        nb_detector, pa_detector = load_both_models()
    
    # Display metrics comparison
    st.subheader("📊 Performance Metrics Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Multinomial Naive Bayes")
        st.metric("Accuracy", f"{nb_detector.get_accuracy() * 100:.2f}%")
        st.metric("Precision", f"{nb_detector.get_precision() * 100:.2f}%")
        st.metric("Recall", f"{nb_detector.get_recall() * 100:.2f}%")
        st.metric("F1 Score", f"{nb_detector.get_f1_score() * 100:.2f}%")
        
        # Confusion matrix for NB
        cm_nb = nb_detector.get_confusion_matrix()
        if cm_nb is not None:
            fig_nb = px.imshow(cm_nb,
                             text_auto=True,
                             aspect="auto",
                             color_continuous_scale="Blues",
                             labels=dict(x="Predicted", y="Actual"),
                             x=['FAKE', 'REAL'],
                             y=['FAKE', 'REAL'])
            fig_nb.update_layout(title="Confusion Matrix - Multinomial NB", height=300)
            st.plotly_chart(fig_nb, use_container_width=True)
    
    with col2:
        st.markdown("### Passive Aggressive Classifier")
        st.metric("Accuracy", f"{pa_detector.get_accuracy() * 100:.2f}%")
        st.metric("Precision", f"{pa_detector.get_precision() * 100:.2f}%")
        st.metric("Recall", f"{pa_detector.get_recall() * 100:.2f}%")
        st.metric("F1 Score", f"{pa_detector.get_f1_score() * 100:.2f}%")
        
        # Confusion matrix for PA
        cm_pa = pa_detector.get_confusion_matrix()
        if cm_pa is not None:
            fig_pa = px.imshow(cm_pa,
                             text_auto=True,
                             aspect="auto",
                             color_continuous_scale="Oranges",
                             labels=dict(x="Predicted", y="Actual"),
                             x=['FAKE', 'REAL'],
                             y=['FAKE', 'REAL'])
            fig_pa.update_layout(title="Confusion Matrix - Passive Aggressive", height=300)
            st.plotly_chart(fig_pa, use_container_width=True)
    
    # Metrics comparison bar chart
    st.subheader("📈 Visual Comparison")
    
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
        'Multinomial NB': [
            nb_detector.get_accuracy() * 100,
            nb_detector.get_precision() * 100,
            nb_detector.get_recall() * 100,
            nb_detector.get_f1_score() * 100
        ],
        'Passive Aggressive': [
            pa_detector.get_accuracy() * 100,
            pa_detector.get_precision() * 100,
            pa_detector.get_recall() * 100,
            pa_detector.get_f1_score() * 100
        ]
    })
    
    fig = px.bar(metrics_df, x='Metric', y=['Multinomial NB', 'Passive Aggressive'],
                 barmode='group',
                 title="Model Performance Metrics Comparison",
                 labels={'value': 'Score (%)', 'variable': 'Model'},
                 color_discrete_map={'Multinomial NB': '#1f77b4', 'Passive Aggressive': '#ff7f0e'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Side-by-side prediction test
    st.subheader("🔬 Compare Predictions")
    st.write("Test both models on the same headline to see how they differ:")
    
    test_headline = st.text_area(
        "Enter a headline to test both models:",
        height=80,
        placeholder="Type a news headline here..."
    )
    
    if st.button("🧪 Test Both Models", type="primary"):
        if test_headline.strip():
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### Multinomial NB Prediction")
                pred_nb, conf_nb = nb_detector.predict(test_headline)
                if pred_nb == "REAL":
                    st.success(f"✅ **REAL NEWS**")
                else:
                    st.error(f"❌ **FAKE NEWS**")
                st.info(f"Confidence: {conf_nb:.1f}%")
            
            with col2:
                st.markdown("### Passive Aggressive Prediction")
                pred_pa, conf_pa = pa_detector.predict(test_headline)
                if pred_pa == "REAL":
                    st.success(f"✅ **REAL NEWS**")
                else:
                    st.error(f"❌ **FAKE NEWS**")
                st.info(f"Confidence: {conf_pa:.1f}%")
            
            # Agreement status
            if pred_nb == pred_pa:
                st.success("✅ Both models agree on the prediction!")
            else:
                st.warning("⚠️ Models disagree! This headline may be borderline or ambiguous.")
        else:
            st.warning("Please enter a headline to test!")

def custom_dataset_training():
    """Custom dataset upload and model training"""
    st.header("🗂️ Train with Custom Dataset")
    
    st.markdown("""
    Upload your own dataset to train a custom fake news detection model.
    
    **Dataset Requirements:**
    - CSV format with at least two columns
    - A `text` or `headline` column containing news headlines
    - A `label` column with values `REAL` or `FAKE`
    - Minimum 20 samples recommended for training
    """)
    
    # File uploader
    uploaded_file = st.file_uploader("Upload Training Dataset (CSV)", type="csv", key="custom_dataset")
    
    if uploaded_file is not None:
        try:
            # Read CSV file
            df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ Dataset uploaded successfully! Found {len(df)} samples.")
            
            # Validate columns
            text_column = None
            if 'text' in df.columns:
                text_column = 'text'
            elif 'headline' in df.columns:
                text_column = 'headline'
            else:
                st.error("❌ CSV must contain a 'text' or 'headline' column")
                return
            
            if 'label' not in df.columns:
                st.error("❌ CSV must contain a 'label' column with REAL/FAKE values")
                return
            
            # Standardize column names
            df = df.rename(columns={text_column: 'text'})
            
            # Validate labels
            unique_labels = df['label'].unique()
            valid_labels = all(label in ['REAL', 'FAKE'] for label in unique_labels if pd.notna(label))
            
            if not valid_labels:
                st.error("❌ Label column must contain only 'REAL' or 'FAKE' values")
                return
            
            # Show dataset statistics
            st.subheader("📊 Dataset Statistics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Samples", len(df))
            with col2:
                real_count = sum(df['label'] == 'REAL')
                st.metric("REAL News", real_count)
            with col3:
                fake_count = sum(df['label'] == 'FAKE')
                st.metric("FAKE News", fake_count)
            
            # Show data preview
            st.subheader("📋 Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Check class balance
            balance_ratio = min(real_count, fake_count) / max(real_count, fake_count) if max(real_count, fake_count) > 0 else 0
            if balance_ratio < 0.3:
                st.warning("⚠️ Dataset is imbalanced. Consider adding more samples of the minority class for better performance.")
            
            # Model selection
            st.subheader("⚙️ Model Configuration")
            model_type = st.selectbox(
                "Select Model Type",
                ["multinomial_nb", "passive_aggressive"],
                format_func=lambda x: "Multinomial Naive Bayes" if x == "multinomial_nb" else "Passive Aggressive Classifier"
            )
            
            # Train button
            if st.button("🚀 Train Model", type="primary"):
                if len(df) < 10:
                    st.error("❌ Need at least 10 samples to train the model")
                    return
                
                with st.spinner("Training model on custom dataset..."):
                    # Create and train new detector
                    custom_detector = FakeNewsDetector(model_type=model_type)
                    
                    # Train the model
                    accuracy = custom_detector.train(df)
                    
                    # Store in session state for use in predictions
                    st.session_state['custom_detector'] = custom_detector
                    st.session_state['custom_dataset_name'] = uploaded_file.name
                
                st.success(f"✅ Model trained successfully!")
                
                # Display training results
                st.subheader("📈 Training Results")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{custom_detector.get_accuracy() * 100:.2f}%")
                with col2:
                    st.metric("Precision", f"{custom_detector.get_precision() * 100:.2f}%")
                with col3:
                    st.metric("Recall", f"{custom_detector.get_recall() * 100:.2f}%")
                with col4:
                    st.metric("F1 Score", f"{custom_detector.get_f1_score() * 100:.2f}%")
                
                # Confusion matrix
                cm = custom_detector.get_confusion_matrix()
                if cm is not None:
                    fig = px.imshow(cm,
                                  text_auto=True,
                                  aspect="auto",
                                  color_continuous_scale="Greens",
                                  labels=dict(x="Predicted", y="Actual"),
                                  x=['FAKE', 'REAL'],
                                  y=['FAKE', 'REAL'])
                    fig.update_layout(title="Confusion Matrix - Custom Model", height=400)
                    st.plotly_chart(fig, use_container_width=True)
                
                st.info("💡 Your custom model is now stored in the session. You can use it for predictions below!")
        
        except Exception as e:
            st.error(f"❌ Error processing dataset: {str(e)}")
            st.info("Please ensure your CSV file is properly formatted.")
    
    # Test custom model section
    if 'custom_detector' in st.session_state:
        st.markdown("---")
        st.subheader("🧪 Test Custom Model")
        
        dataset_name = st.session_state.get('custom_dataset_name', 'Custom Dataset')
        st.info(f"📌 Using model trained on: **{dataset_name}**")
        
        test_headline = st.text_area(
            "Enter a headline to test your custom model:",
            height=80,
            placeholder="Type a news headline here...",
            key="custom_test_headline"
        )
        
        if st.button("🔍 Analyze with Custom Model", type="primary"):
            if test_headline.strip():
                custom_detector = st.session_state['custom_detector']
                
                with st.spinner("Analyzing with custom model..."):
                    explanation = custom_detector.explain_prediction(test_headline)
                
                prediction = explanation['prediction']
                confidence = explanation['confidence']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == "REAL":
                        st.success(f"✅ **REAL NEWS**")
                    else:
                        st.error(f"❌ **FAKE NEWS**")
                    st.metric("Confidence", f"{confidence:.1f}%")
                
                with col2:
                    # Show top keywords
                    influential_words = explanation['influential_words']
                    if influential_words:
                        st.write("**Top Keywords:**")
                        for word in influential_words[:5]:
                            direction_emoji = "🟢" if word['direction'] == 'REAL' else "🔴"
                            st.write(f"{direction_emoji} {word['word']}")
            else:
                st.warning("Please enter a headline to analyze!")

if __name__ == "__main__":
    main()
