"""
Machine Learning Models for Quora Duplicate Question Detection
Includes traditional ML (XGBoost, Random Forest) and deep learning (BERT, SBERT)
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader


class BaseModel:
    """Base class for all models"""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.scaler = None
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train the model"""
        raise NotImplementedError
    
    def predict(self, X):
        """Make predictions"""
        raise NotImplementedError
    
    def predict_proba(self, X):
        """Predict probabilities"""
        raise NotImplementedError
    
    def save(self, path: str):
        """Save model to disk"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'model_name': self.model_name
        }, path)
    
    def load(self, path: str):
        """Load model from disk"""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data.get('scaler')
        self.model_name = data['model_name']


class LogisticRegressionModel(BaseModel):
    """Logistic Regression with feature scaling"""
    
    def __init__(self, config: Dict = None):
        super().__init__("LogisticRegression")
        self.config = config or {}
        self.scaler = StandardScaler()
        
        self.model = LogisticRegression(
            C=self.config.get('C', 1.0),
            class_weight=self.config.get('class_weight', 'balanced'),
            max_iter=self.config.get('max_iter', 1000),
            random_state=self.config.get('random_state', 42)
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train logistic regression"""
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate on validation if provided
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_pred = self.model.predict(X_val_scaled)
            accuracy = accuracy_score(y_val, y_pred)
            print(f"Validation Accuracy: {accuracy:.4f}")
        
        return self
    
    def predict(self, X):
        """Make predictions"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]


class RandomForestModel(BaseModel):
    """Random Forest Classifier"""
    
    def __init__(self, config: Dict = None):
        super().__init__("RandomForest")
        self.config = config or {}
        
        self.model = RandomForestClassifier(
            n_estimators=self.config.get('n_estimators', 200),
            max_depth=self.config.get('max_depth', 20),
            min_samples_split=self.config.get('min_samples_split', 5),
            class_weight=self.config.get('class_weight', 'balanced'),
            random_state=self.config.get('random_state', 42),
            n_jobs=-1
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train random forest"""
        self.model.fit(X_train, y_train)
        
        if X_val is not None and y_val is not None:
            y_pred = self.model.predict(X_val)
            accuracy = accuracy_score(y_val, y_pred)
            print(f"Validation Accuracy: {accuracy:.4f}")
        
        return self
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        return self.model.predict_proba(X)[:, 1]
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance"""
        if self.model is None:
            return None
        
        return pd.DataFrame({
            'feature': range(self.model.n_features_in_),
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)


class XGBoostModel(BaseModel):
    """XGBoost Gradient Boosting Model"""
    
    def __init__(self, config: Dict = None):
        super().__init__("XGBoost")
        self.config = config or {}
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train XGBoost"""
        # Calculate scale_pos_weight for class imbalance
        scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train) if sum(y_train) > 0 else 1
        
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': self.config.get('max_depth', 7),
            'learning_rate': self.config.get('learning_rate', 0.1),
            'subsample': self.config.get('subsample', 0.8),
            'colsample_bytree': self.config.get('colsample_bytree', 0.8),
            'scale_pos_weight': scale_pos_weight,
            'seed': 42
        }
        
        # Create DMatrix
        dtrain = xgb.DMatrix(X_train, label=y_train)
        
        evals = [(dtrain, 'train')]
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            evals.append((dval, 'val'))
        
        # Train
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=self.config.get('n_estimators', 1000),
            evals=evals,
            early_stopping_rounds=self.config.get('early_stopping_rounds', 50),
            verbose_eval=10
        )
        
        return self
    
    def predict(self, X):
        """Make predictions"""
        dtest = xgb.DMatrix(X)
        proba = self.model.predict(dtest)
        return (proba > 0.5).astype(int)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        dtest = xgb.DMatrix(X)
        return self.model.predict(dtest)


class SentenceBERTModel:
    """Sentence-BERT for semantic similarity"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.model_name = config.get('model_name', 'all-MiniLM-L6-v2')
        self.threshold = config.get('similarity_threshold', 0.85)
        self.model = SentenceTransformer(self.model_name)
    
    def train(self, train_pairs: List[Tuple[str, str, int]], output_path: str = './sbert_model'):
        """
        Fine-tune Sentence-BERT on question pairs
        
        Args:
            train_pairs: List of (q1, q2, label) tuples
            output_path: Path to save the model
        """
        # Prepare training examples
        train_examples = [
            InputExample(texts=[q1, q2], label=float(label))
            for q1, q2, label in train_pairs
        ]
        
        # Create dataloader
        train_dataloader = DataLoader(
            train_examples,
            shuffle=True,
            batch_size=self.config.get('batch_size', 16)
        )
        
        # Define loss
        train_loss = losses.CosineSimilarityLoss(self.model)
        
        # Train
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=self.config.get('epochs', 4),
            warmup_steps=self.config.get('warmup_steps', 100),
            output_path=output_path
        )
        
        print(f"Model saved to {output_path}")
        return self
    
    def predict(self, q1: str, q2: str) -> Tuple[int, float]:
        """
        Predict if questions are duplicates
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Tuple of (prediction, similarity_score)
        """
        embeddings = self.model.encode([q1, q2])
        
        # Calculate cosine similarity
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        
        prediction = 1 if similarity > self.threshold else 0
        
        return prediction, float(similarity)
    
    def predict_batch(self, question_pairs: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict for multiple question pairs
        
        Args:
            question_pairs: List of (q1, q2) tuples
            
        Returns:
            Tuple of (predictions, similarities)
        """
        predictions = []
        similarities = []
        
        for q1, q2 in question_pairs:
            pred, sim = self.predict(q1, q2)
            predictions.append(pred)
            similarities.append(sim)
        
        return np.array(predictions), np.array(similarities)
    
    def save(self, path: str):
        """Save model"""
        self.model.save(path)
    
    def load(self, path: str):
        """Load model"""
        self.model = SentenceTransformer(path)


class EnsembleModel:
    """
    Ensemble of multiple models for improved performance
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.xgboost_model = None
        self.sbert_model = None
        self.weights = {
            'xgboost': self.config.get('xgboost_weight', 0.4),
            'sbert': self.config.get('sbert_weight', 0.6)
        }
        self.threshold = self.config.get('threshold', 0.5)
    
    def set_models(self, xgboost_model, sbert_model):
        """Set the component models"""
        self.xgboost_model = xgboost_model
        self.sbert_model = sbert_model
    
    def predict(self, features: np.ndarray, q1: str, q2: str) -> Tuple[int, float]:
        """
        Ensemble prediction
        
        Args:
            features: Feature vector for XGBoost
            q1: First question for SBERT
            q2: Second question for SBERT
            
        Returns:
            Tuple of (prediction, confidence)
        """
        # XGBoost prediction
        xgb_prob = self.xgboost_model.predict_proba(features.reshape(1, -1))[0]
        
        # SBERT prediction
        _, sbert_sim = self.sbert_model.predict(q1, q2)
        
        # Weighted ensemble
        final_prob = (
            self.weights['xgboost'] * xgb_prob +
            self.weights['sbert'] * sbert_sim
        )
        
        prediction = 1 if final_prob > self.threshold else 0
        
        return prediction, float(final_prob)


class ModelEvaluator:
    """Evaluate model performance with comprehensive metrics"""
    
    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> Dict[str, float]:
        """
        Compute evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0)
        }
        
        if y_prob is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        
        return metrics
    
    @staticmethod
    def print_evaluation(metrics: Dict[str, float]):
        """Print evaluation metrics"""
        print("\n" + "="*50)
        print("MODEL EVALUATION METRICS")
        print("="*50)
        for metric_name, metric_value in metrics.items():
            print(f"{metric_name.upper()}: {metric_value:.4f}")
        print("="*50 + "\n")


# Example usage
if __name__ == "__main__":
    # Generate sample data
    np.random.seed(42)
    X_train = np.random.randn(1000, 20)
    y_train = np.random.randint(0, 2, 1000)
    X_val = np.random.randn(200, 20)
    y_val = np.random.randint(0, 2, 200)
    
    # Train XGBoost
    print("Training XGBoost...")
    xgb_model = XGBoostModel({'max_depth': 5, 'learning_rate': 0.1})
    xgb_model.train(X_train, y_train, X_val, y_val)
    
    # Evaluate
    y_pred = xgb_model.predict(X_val)
    y_prob = xgb_model.predict_proba(X_val)
    
    metrics = ModelEvaluator.evaluate(y_val, y_pred, y_prob)
    ModelEvaluator.print_evaluation(metrics)
    
    # Train Sentence-BERT
    print("\nTraining Sentence-BERT...")
    sbert_model = SentenceBERTModel({'model_name': 'all-MiniLM-L6-v2'})
    
    # Test prediction
    q1 = "What is machine learning?"
    q2 = "How does ML work?"
    pred, sim = sbert_model.predict(q1, q2)
    print(f"\nQuestion 1: {q1}")
    print(f"Question 2: {q2}")
    print(f"Prediction: {'Duplicate' if pred == 1 else 'Not Duplicate'}")
    print(f"Similarity: {sim:.4f}")
