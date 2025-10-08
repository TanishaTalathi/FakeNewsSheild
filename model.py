import pandas as pd
import numpy as np
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
import re
import string

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

from nltk.corpus import stopwords

class FakeNewsDetector:
    def __init__(self, model_type='multinomial_nb'):
        """Initialize the Fake News Detection model
        
        Args:
            model_type: 'multinomial_nb' or 'passive_aggressive'
        """
        self.model_type = model_type
        self.pipeline = None
        self.accuracy = None
        self.confusion_mat = None
        self.is_trained = False
        self.precision = None
        self.recall = None
        self.f1 = None
        self.X_test = None
        self.y_test = None
        
    def preprocess_text(self, text):
        """Preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def train(self, data):
        """Train the model on the provided dataset"""
        # Preprocess the text data
        data['processed_text'] = data['text'].apply(self.preprocess_text)
        
        # Select classifier based on model type
        if self.model_type == 'passive_aggressive':
            classifier = PassiveAggressiveClassifier(max_iter=50, random_state=42)
        else:  # multinomial_nb
            classifier = MultinomialNB(alpha=1.0)
        
        # Create pipeline with TF-IDF vectorizer and selected classifier
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                stop_words='english',
                max_df=0.7,
                min_df=2,
                ngram_range=(1, 2),
                max_features=5000
            )),
            ('classifier', classifier)
        ])
        
        # Split the data
        X = data['processed_text']
        y = data['label']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Store test data for later use
        self.X_test = X_test
        self.y_test = y_test
        
        # Train the model
        self.pipeline.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = self.pipeline.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.precision = precision_score(y_test, y_pred, pos_label='REAL', average='binary')
        self.recall = recall_score(y_test, y_pred, pos_label='REAL', average='binary')
        self.f1 = f1_score(y_test, y_pred, pos_label='REAL', average='binary')
        self.confusion_mat = confusion_matrix(y_test, y_pred, labels=['FAKE', 'REAL'])
        
        self.is_trained = True
        
        return self.accuracy
    
    def predict(self, text):
        """Predict if a headline is fake or real"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Preprocess the input text
        processed_text = self.preprocess_text(text)
        
        # Make prediction
        prediction = self.pipeline.predict([processed_text])[0]
        
        # Get confidence score
        if hasattr(self.pipeline.named_steps['classifier'], 'predict_proba'):
            # For classifiers that support probability (like MultinomialNB)
            probabilities = self.pipeline.predict_proba([processed_text])[0]
            confidence = max(probabilities) * 100
        else:
            # For classifiers without probability (like PassiveAggressiveClassifier)
            # Use decision function
            decision_value = self.pipeline.decision_function([processed_text])[0]
            # Convert to confidence percentage (sigmoid-like transformation)
            confidence = (1 / (1 + np.exp(-abs(decision_value)))) * 100
        
        return prediction, confidence
    
    def get_accuracy(self):
        """Get the model's accuracy score"""
        return self.accuracy if self.accuracy is not None else 0.0
    
    def get_precision(self):
        """Get the model's precision score"""
        return self.precision if self.precision is not None else 0.0
    
    def get_recall(self):
        """Get the model's recall score"""
        return self.recall if self.recall is not None else 0.0
    
    def get_f1_score(self):
        """Get the model's F1 score"""
        return self.f1 if self.f1 is not None else 0.0
    
    def get_confusion_matrix(self):
        """Get the confusion matrix"""
        return self.confusion_mat
    
    def get_model_name(self):
        """Get the model name"""
        if self.model_type == 'passive_aggressive':
            return "Passive Aggressive Classifier"
        else:
            return "Multinomial Naive Bayes"
    
    def get_feature_importance(self, top_n=20):
        """Get the most important features (words) for classification"""
        if not self.is_trained:
            return None
        
        # Get feature names from TF-IDF vectorizer
        feature_names = self.pipeline.named_steps['tfidf'].get_feature_names_out()
        
        classifier = self.pipeline.named_steps['classifier']
        
        # Check if classifier supports feature importance
        if hasattr(classifier, 'feature_log_prob_'):
            # For Multinomial NB - use log probabilities
            fake_log_probs = classifier.feature_log_prob_[0]
            real_log_probs = classifier.feature_log_prob_[1]
            prob_diff = real_log_probs - fake_log_probs
        elif hasattr(classifier, 'coef_'):
            # For linear classifiers like Passive Aggressive - use coefficients
            prob_diff = classifier.coef_[0]
        else:
            return None
        
        # Get top features
        top_indices = prob_diff.argsort()[-top_n:][::-1]
        top_features = [(feature_names[i], prob_diff[i]) for i in top_indices]
        
        return top_features
    
    def explain_prediction(self, text, top_n=10):
        """Get explanation for a specific prediction showing influential words
        
        Args:
            text: The text to explain
            top_n: Number of top influential words to return
            
        Returns:
            Dictionary containing prediction, confidence, and influential words
        """
        if not self.is_trained:
            return None
        
        # Preprocess and vectorize the text
        processed_text = self.preprocess_text(text)
        vectorized = self.pipeline.named_steps['tfidf'].transform([processed_text])
        
        # Get prediction
        prediction = self.pipeline.predict([processed_text])[0]
        
        # Get confidence
        if hasattr(self.pipeline.named_steps['classifier'], 'predict_proba'):
            probabilities = self.pipeline.predict_proba([processed_text])[0]
            confidence = max(probabilities) * 100
        else:
            decision_value = self.pipeline.decision_function([processed_text])[0]
            confidence = (1 / (1 + np.exp(-abs(decision_value)))) * 100
        
        # Get feature names and their importance for this text
        feature_names = self.pipeline.named_steps['tfidf'].get_feature_names_out()
        classifier = self.pipeline.named_steps['classifier']
        
        # Get the non-zero features in this text
        text_features = vectorized.toarray()[0]
        non_zero_indices = np.where(text_features > 0)[0]
        
        # Calculate word importance scores
        word_scores = []
        
        if hasattr(classifier, 'feature_log_prob_'):
            # For Multinomial NB - use difference between class probabilities
            fake_log_probs = classifier.feature_log_prob_[0]
            real_log_probs = classifier.feature_log_prob_[1]
            # Positive values indicate REAL, negative indicate FAKE
            feature_importance = real_log_probs - fake_log_probs
        elif hasattr(classifier, 'coef_'):
            # For linear classifiers - coefficients already indicate direction
            feature_importance = classifier.coef_[0]
        else:
            feature_importance = np.zeros(len(feature_names))
        
        # Get scores for words in this text
        for idx in non_zero_indices:
            word = feature_names[idx]
            tfidf_score = text_features[idx]
            importance = feature_importance[idx]
            # Use signed importance to preserve direction
            combined_score = tfidf_score * abs(importance)
            
            word_scores.append({
                'word': word,
                'tfidf': tfidf_score,
                'importance': importance,
                'combined_score': combined_score,
                'direction': 'REAL' if importance > 0 else 'FAKE'
            })
        
        # Sort by combined score and get top words
        word_scores.sort(key=lambda x: x['combined_score'], reverse=True)
        top_words = word_scores[:top_n]
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'influential_words': top_words
        }
