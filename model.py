import pandas as pd
import numpy as np
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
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
    def __init__(self):
        """Initialize the Fake News Detection model"""
        self.pipeline = None
        self.accuracy = None
        self.confusion_mat = None
        self.is_trained = False
        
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
        
        # Create pipeline with TF-IDF vectorizer and Multinomial Naive Bayes
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                stop_words='english',
                max_df=0.7,
                min_df=2,
                ngram_range=(1, 2),
                max_features=5000
            )),
            ('classifier', MultinomialNB(alpha=1.0))
        ])
        
        # Split the data
        X = data['processed_text']
        y = data['label']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train the model
        self.pipeline.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = self.pipeline.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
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
        
        # Get prediction probabilities for confidence score
        probabilities = self.pipeline.predict_proba([processed_text])[0]
        
        # Get confidence as the maximum probability percentage
        confidence = max(probabilities) * 100
        
        return prediction, confidence
    
    def get_accuracy(self):
        """Get the model's accuracy score"""
        return self.accuracy if self.accuracy is not None else 0.0
    
    def get_confusion_matrix(self):
        """Get the confusion matrix"""
        return self.confusion_mat
    
    def get_feature_importance(self, top_n=20):
        """Get the most important features (words) for classification"""
        if not self.is_trained:
            return None
        
        # Get feature names from TF-IDF vectorizer
        feature_names = self.pipeline.named_steps['tfidf'].get_feature_names_out()
        
        # Get feature log probabilities from Multinomial NB
        fake_log_probs = self.pipeline.named_steps['classifier'].feature_log_prob_[0]
        real_log_probs = self.pipeline.named_steps['classifier'].feature_log_prob_[1]
        
        # Calculate the difference (words more indicative of fake vs real)
        prob_diff = real_log_probs - fake_log_probs
        
        # Get top features
        top_indices = prob_diff.argsort()[-top_n:][::-1]
        top_features = [(feature_names[i], prob_diff[i]) for i in top_indices]
        
        return top_features
