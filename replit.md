# Fake News Detection System

## Overview

This is a comprehensive Streamlit-based web application that uses machine learning to detect fake news headlines. The system employs Natural Language Processing (NLP) techniques and classification algorithms (Multinomial Naive Bayes and Passive Aggressive Classifier) to analyze news headlines and determine their credibility. The application provides an interactive interface for users to test headlines, compare models, visualize performance metrics, and train custom models with their own datasets.

## Recent Changes (October 8, 2025)

### New Features Added:
1. **Batch Prediction Analysis**: Upload CSV files to analyze multiple headlines at once with downloadable results and aggregated statistics
2. **Model Comparison**: Side-by-side comparison of Multinomial NB and Passive Aggressive classifiers with performance metrics
3. **Enhanced Visualization Dashboard**: Comprehensive metrics dashboard in sidebar showing accuracy, precision, recall, F1-score, confusion matrix breakdown, and specificity
4. **Keyword Explanation Feature**: Shows top influential words for each prediction with direction indicators (REAL/FAKE) and text highlighting
5. **Custom Dataset Training**: Upload custom CSV datasets to train personalized models with full metrics visualization and testing interface

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
**Problem**: Need an interactive, user-friendly interface for news headline analysis
**Solution**: Streamlit web framework
- Provides immediate feedback with real-time predictions
- Built-in caching mechanisms for model persistence (`@st.cache_resource`)
- Responsive layout with sidebar for model information and main area for predictions
- Plotly integration for interactive visualizations

**Pros**: 
- Rapid development with minimal frontend code
- Built-in state management
- Easy deployment

**Cons**: 
- Limited customization compared to traditional web frameworks
- Single-page application constraints

### Machine Learning Pipeline
**Problem**: Need accurate, efficient text classification for fake news detection
**Solution**: Scikit-learn pipeline with TfidfVectorizer and interchangeable classifiers

**Architecture Components**:
1. **Text Preprocessing**: Lowercase conversion, punctuation removal, whitespace normalization, stopword filtering
2. **Feature Extraction**: TF-IDF (Term Frequency-Inverse Document Frequency) vectorization with max_df=0.7 to filter common terms
3. **Classification Models**: 
   - Multinomial Naive Bayes (primary model)
   - Passive Aggressive Classifier (alternative for comparison)

**Design Pattern**: Pipeline pattern encapsulating preprocessing, vectorization, and classification stages

**Pros**:
- Modular architecture allows easy model swapping
- TF-IDF effectively captures text importance
- Naive Bayes performs well on text classification with limited data

**Cons**:
- TF-IDF loses word order context
- Limited training data may affect generalization

### Data Management
**Problem**: Need training data for model development and testing
**Solution**: In-memory dataset with balanced real/fake news examples

**Structure**:
- Training data embedded directly in `data.py`
- Balanced dataset with 20+ examples each of real and fake news
- Diverse headline categories (science, politics, health, conspiracy theories)

**Alternatives Considered**: External CSV files, database storage
**Rationale**: Embedded data simplifies deployment and ensures consistency

### Model Evaluation
**Problem**: Need comprehensive metrics to assess model performance
**Solution**: Multi-metric evaluation system

**Metrics Tracked**:
- Accuracy score
- Confusion matrix
- Precision, Recall, F1-score
- Test/train split storage for detailed analysis

**Design Decision**: Store test data and predictions for visualization and debugging purposes

## External Dependencies

### Python Libraries
- **streamlit**: Web application framework for the user interface
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical operations
- **plotly**: Interactive visualization (express and graph_objects modules)
- **scikit-learn**: Machine learning pipeline components
  - TfidfVectorizer: Text feature extraction
  - MultinomialNB: Naive Bayes classifier
  - PassiveAggressiveClassifier: Alternative classification algorithm
  - train_test_split: Data splitting
  - Metrics modules: Model evaluation
- **nltk**: Natural Language Toolkit
  - Stopwords corpus for text preprocessing

### Data Dependencies
- **NLTK Stopwords Corpus**: Downloaded programmatically on first run for text preprocessing

### No External Services
- No database connections (in-memory data storage)
- No external APIs or third-party services
- No authentication mechanisms (open access application)
- Self-contained deployment model