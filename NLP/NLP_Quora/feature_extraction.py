"""
Feature Engineering Module for Quora Duplicate Question Detection
Extracts lexical, fuzzy, TF-IDF, word embedding, and sentence embedding features
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from scipy.spatial.distance import cosine
from fuzzywuzzy import fuzz
import gensim.downloader as api
from sentence_transformers import SentenceTransformer
import spacy

# Load models (done once at module level for efficiency)
nlp = spacy.load("en_core_web_sm")


class FeatureExtractor:
    """
    Comprehensive feature extraction for question pairs
    """
    
    def __init__(self, config: Dict = None):
        """
        Initialize feature extractor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.tfidf_vectorizer = None
        self.word2vec_model = None
        self.sbert_model = None
        self.nlp = nlp
        
        # Initialize models based on config
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize ML models"""
        # TF-IDF
        if self.config.get('use_tfidf_features', True):
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.config.get('tfidf_max_features', 5000),
                min_df=self.config.get('tfidf_min_df', 3),
                max_df=self.config.get('tfidf_max_df', 0.9),
                ngram_range=self.config.get('tfidf_ngram_range', (1, 2))
            )
        
        # Word2Vec (optional - large download)
        if self.config.get('use_word2vec_features', False):
            try:
                print("Loading Word2Vec model...")
                self.word2vec_model = api.load('word2vec-google-news-300')
            except Exception as e:
                print(f"Could not load Word2Vec: {e}")
                self.word2vec_model = None
        
        # Sentence-BERT
        if self.config.get('use_sbert_features', True):
            model_name = self.config.get('sbert_model', 'all-MiniLM-L6-v2')
            print(f"Loading Sentence-BERT model: {model_name}...")
            self.sbert_model = SentenceTransformer(model_name)
    
    # ==================== LEXICAL FEATURES ====================
    
    def extract_lexical_features(self, q1: str, q2: str) -> Dict[str, float]:
        """
        Extract word-level similarity features
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Dictionary of lexical features
        """
        q1_tokens = set(q1.lower().split())
        q2_tokens = set(q2.lower().split())
        
        # Common and total words
        common_words = q1_tokens & q2_tokens
        total_words = q1_tokens | q2_tokens
        
        # Avoid division by zero
        total_count = len(total_words) if len(total_words) > 0 else 1
        max_len = max(len(q1_tokens), len(q2_tokens)) if max(len(q1_tokens), len(q2_tokens)) > 0 else 1
        
        features = {
            # Word overlap
            'word_common': len(common_words),
            'word_total': len(total_words),
            'word_share': len(common_words) / total_count,
            
            # Jaccard similarity
            'jaccard_similarity': len(common_words) / total_count,
            
            # Length features
            'len_q1': len(q1_tokens),
            'len_q2': len(q2_tokens),
            'len_diff': abs(len(q1_tokens) - len(q2_tokens)),
            'len_ratio': min(len(q1_tokens), len(q2_tokens)) / max_len,
            
            # Character-level
            'char_len_q1': len(q1),
            'char_len_q2': len(q2),
            'char_diff': abs(len(q1) - len(q2)),
            'char_ratio': min(len(q1), len(q2)) / max(len(q1), len(q2)) if max(len(q1), len(q2)) > 0 else 0
        }
        
        return features
    
    # ==================== FUZZY MATCHING FEATURES ====================
    
    def extract_fuzzy_features(self, q1: str, q2: str) -> Dict[str, float]:
        """
        Extract fuzzy string matching features
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Dictionary of fuzzy matching features
        """
        return {
            'fuzz_ratio': fuzz.ratio(q1, q2) / 100.0,
            'fuzz_partial_ratio': fuzz.partial_ratio(q1, q2) / 100.0,
            'token_sort_ratio': fuzz.token_sort_ratio(q1, q2) / 100.0,
            'token_set_ratio': fuzz.token_set_ratio(q1, q2) / 100.0
        }
    
    # ==================== TF-IDF FEATURES ====================
    
    def fit_tfidf(self, questions: List[str]):
        """
        Fit TF-IDF vectorizer on corpus
        
        Args:
            questions: List of all questions
        """
        if self.tfidf_vectorizer is not None:
            self.tfidf_vectorizer.fit(questions)
    
    def extract_tfidf_features(self, q1: str, q2: str) -> Dict[str, float]:
        """
        Extract TF-IDF based similarity features
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Dictionary of TF-IDF features
        """
        if self.tfidf_vectorizer is None:
            return {'tfidf_cosine': 0.0}
        
        try:
            q1_vec = self.tfidf_vectorizer.transform([q1])
            q2_vec = self.tfidf_vectorizer.transform([q2])
            
            cos_sim = cosine_similarity(q1_vec, q2_vec)[0][0]
            
            return {
                'tfidf_cosine': float(cos_sim)
            }
        except:
            return {'tfidf_cosine': 0.0}
    
    # ==================== WORD2VEC FEATURES ====================
    
    def get_word2vec_embedding(self, text: str) -> np.ndarray:
        """
        Get average Word2Vec embedding for text
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        if self.word2vec_model is None:
            return np.zeros(300)
        
        tokens = text.lower().split()
        vectors = []
        
        for token in tokens:
            if token in self.word2vec_model:
                vectors.append(self.word2vec_model[token])
        
        if vectors:
            return np.mean(vectors, axis=0)
        else:
            return np.zeros(300)
    
    def extract_word2vec_features(self, q1: str, q2: str) -> Dict[str, float]:
        """
        Extract Word2Vec embedding similarity features
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Dictionary of Word2Vec features
        """
        if self.word2vec_model is None:
            return {
                'word2vec_cosine': 0.0,
                'word2vec_euclidean': 0.0
            }
        
        q1_emb = self.get_word2vec_embedding(q1)
        q2_emb = self.get_word2vec_embedding(q2)
        
        # Cosine similarity
        cos_sim = 1 - cosine(q1_emb, q2_emb) if np.any(q1_emb) and np.any(q2_emb) else 0.0
        
        # Euclidean distance
        eucl_dist = np.linalg.norm(q1_emb - q2_emb)
        
        return {
            'word2vec_cosine': float(cos_sim),
            'word2vec_euclidean': float(eucl_dist)
        }
    
    # ==================== SENTENCE-BERT FEATURES ====================
    
    def extract_sbert_features(self, q1: str, q2: str) -> Dict[str, float]:
        """
        Extract Sentence-BERT embedding features
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Dictionary of SBERT features
        """
        if self.sbert_model is None:
            return {
                'sbert_cosine': 0.0,
                'sbert_euclidean': 0.0
            }
        
        # Get embeddings
        embeddings = self.sbert_model.encode([q1, q2])
        q1_emb = embeddings[0]
        q2_emb = embeddings[1]
        
        # Cosine similarity
        cos_sim = 1 - cosine(q1_emb, q2_emb)
        
        # Euclidean distance
        eucl_dist = np.linalg.norm(q1_emb - q2_emb)
        
        # Manhattan distance
        manh_dist = np.sum(np.abs(q1_emb - q2_emb))
        
        return {
            'sbert_cosine': float(cos_sim),
            'sbert_euclidean': float(eucl_dist),
            'sbert_manhattan': float(manh_dist)
        }
    
    # ==================== QUESTION-SPECIFIC FEATURES ====================
    
    def extract_question_features(self, q1: str, q2: str) -> Dict[str, float]:
        """
        Extract question-type specific features
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Dictionary of question features
        """
        q1_lower = q1.lower()
        q2_lower = q2.lower()
        
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'which', 'whom', 'whose']
        
        # Detect question type
        q1_type = next((qw for qw in question_words if q1_lower.startswith(qw)), 'other')
        q2_type = next((qw for qw in question_words if q2_lower.startswith(qw)), 'other')
        
        # One-hot encode question types (simplified - just check if same)
        same_type = int(q1_type == q2_type)
        
        return {
            'same_question_type': same_type,
            'both_have_question_mark': int('?' in q1 and '?' in q2),
            'q1_has_question_mark': int('?' in q1),
            'q2_has_question_mark': int('?' in q2)
        }
    
    # ==================== ENTITY FEATURES ====================
    
    def extract_entity_features(self, q1: str, q2: str) -> Dict[str, float]:
        """
        Extract named entity overlap features
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Dictionary of entity features
        """
        doc1 = self.nlp(q1)
        doc2 = self.nlp(q2)
        
        q1_entities = set([ent.text.lower() for ent in doc1.ents])
        q2_entities = set([ent.text.lower() for ent in doc2.ents])
        
        common_entities = q1_entities & q2_entities
        total_entities = q1_entities | q2_entities
        
        total_count = len(total_entities) if len(total_entities) > 0 else 1
        
        return {
            'entity_overlap': len(common_entities),
            'entity_jaccard': len(common_entities) / total_count,
            'entity_count_diff': abs(len(q1_entities) - len(q2_entities)),
            'q1_entity_count': len(q1_entities),
            'q2_entity_count': len(q2_entities)
        }
    
    # ==================== COMBINED FEATURE EXTRACTION ====================
    
    def extract_all_features(self, q1: str, q2: str) -> Dict[str, float]:
        """
        Extract all available features
        
        Args:
            q1: First question
            q2: Second question
            
        Returns:
            Dictionary with all features
        """
        features = {}
        
        # Lexical features
        if self.config.get('use_lexical_features', True):
            features.update(self.extract_lexical_features(q1, q2))
        
        # Fuzzy features
        if self.config.get('use_fuzzy_features', True):
            features.update(self.extract_fuzzy_features(q1, q2))
        
        # TF-IDF features
        if self.config.get('use_tfidf_features', True) and self.tfidf_vectorizer is not None:
            features.update(self.extract_tfidf_features(q1, q2))
        
        # Word2Vec features
        if self.config.get('use_word2vec_features', False):
            features.update(self.extract_word2vec_features(q1, q2))
        
        # Sentence-BERT features
        if self.config.get('use_sbert_features', True):
            features.update(self.extract_sbert_features(q1, q2))
        
        # Question features
        features.update(self.extract_question_features(q1, q2))
        
        # Entity features
        if self.config.get('use_entity_features', True):
            features.update(self.extract_entity_features(q1, q2))
        
        return features
    
    def extract_features_batch(self, question_pairs: List[Tuple[str, str]]) -> pd.DataFrame:
        """
        Extract features for multiple question pairs
        
        Args:
            question_pairs: List of (q1, q2) tuples
            
        Returns:
            DataFrame with features
        """
        features_list = []
        
        for q1, q2 in question_pairs:
            features = self.extract_all_features(q1, q2)
            features_list.append(features)
        
        return pd.DataFrame(features_list)


# Example usage
if __name__ == "__main__":
    # Initialize feature extractor
    config = {
        'use_lexical_features': True,
        'use_fuzzy_features': True,
        'use_sbert_features': True,
        'use_entity_features': True,
        'sbert_model': 'all-MiniLM-L6-v2'
    }
    
    extractor = FeatureExtractor(config)
    
    # Test questions
    q1 = "What is the best way to learn machine learning?"
    q2 = "How can I learn ML effectively?"
    
    # Extract features
    features = extractor.extract_all_features(q1, q2)
    
    print("Extracted Features:")
    for feature_name, feature_value in features.items():
        print(f"{feature_name}: {feature_value:.4f}")
    
    print(f"\nTotal features: {len(features)}")
