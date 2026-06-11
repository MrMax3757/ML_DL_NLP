"""
Text Preprocessing Module for Quora Duplicate Question Detection
Handles cleaning, tokenization, lemmatization, and advanced NLP processing
"""

import re
import string
from typing import Dict, List, Tuple
import spacy
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import contractions

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy model...")
    import os
    os.system("python -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")


class QuestionPreprocessor:
    """
    Comprehensive text preprocessing for question pairs
    """
    
    def __init__(self, config: Dict = None):
        """
        Initialize preprocessor with configuration
        
        Args:
            config: Dictionary with preprocessing settings
        """
        self.config = config or {}
        self.nlp = nlp
        self.stop_words = set(stopwords.words('english'))
        
        # Abbreviation mapping for common terms
        self.abbreviation_map = {
            'ml': 'machine learning',
            'ai': 'artificial intelligence',
            'nlp': 'natural language processing',
            'usa': 'united states',
            'uk': 'united kingdom',
            'nyc': 'new york city',
            'la': 'los angeles',
            'sf': 'san francisco',
            'iot': 'internet of things',
            'api': 'application programming interface',
            'ui': 'user interface',
            'ux': 'user experience'
        }
    
    def clean_text(self, text: str) -> str:
        """
        Basic text cleaning pipeline
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        if self.config.get('lowercase', True):
            text = text.lower()
        
        # Remove URLs
        if self.config.get('remove_urls', True):
            text = re.sub(r'http\S+|www\S+|https\S+', ' URL ', text, flags=re.MULTILINE)
        
        # Remove emails
        if self.config.get('remove_emails', True):
            text = re.sub(r'\S+@\S+', ' EMAIL ', text)
        
        # Normalize numbers
        if self.config.get('normalize_numbers', True):
            text = re.sub(r'\d+', ' NUM ', text)
        
        # Expand contractions (don't -> do not)
        if self.config.get('expand_contractions', True):
            text = contractions.fix(text)
        
        # Remove special characters but keep question marks and apostrophes
        text = re.sub(r'[^a-zA-Z0-9\s\?\'\.]', ' ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered token list
        """
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def lemmatize(self, text: str) -> str:
        """
        Lemmatize text using spaCy
        
        Args:
            text: Input text
            
        Returns:
            Lemmatized text
        """
        doc = self.nlp(text)
        return ' '.join([token.lemma_ for token in doc])
    
    def expand_abbreviations(self, text: str) -> str:
        """
        Expand common abbreviations
        
        Args:
            text: Input text
            
        Returns:
            Text with expanded abbreviations
        """
        words = text.split()
        expanded_words = []
        
        for word in words:
            word_lower = word.lower()
            if word_lower in self.abbreviation_map:
                expanded_words.append(self.abbreviation_map[word_lower])
            else:
                expanded_words.append(word)
        
        return ' '.join(expanded_words)
    
    def extract_pos_features(self, text: str) -> Dict[str, float]:
        """
        Extract Part-of-Speech distribution features
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of POS features
        """
        doc = self.nlp(text)
        total_tokens = len(doc)
        
        if total_tokens == 0:
            return {
                'noun_ratio': 0.0,
                'verb_ratio': 0.0,
                'adj_ratio': 0.0,
                'adv_ratio': 0.0,
                'has_question_word': 0
            }
        
        pos_counts = {}
        for token in doc:
            pos_counts[token.pos_] = pos_counts.get(token.pos_, 0) + 1
        
        question_words = {'what', 'how', 'why', 'when', 'where', 'who', 'which', 'whom', 'whose'}
        has_question_word = int(any(token.text.lower() in question_words for token in doc))
        
        return {
            'noun_ratio': pos_counts.get('NOUN', 0) / total_tokens,
            'verb_ratio': pos_counts.get('VERB', 0) / total_tokens,
            'adj_ratio': pos_counts.get('ADJ', 0) / total_tokens,
            'adv_ratio': pos_counts.get('ADV', 0) / total_tokens,
            'has_question_word': has_question_word
        }
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of entity types and their values
        """
        doc = self.nlp(text)
        
        entities = {
            'PERSON': [],
            'ORG': [],
            'GPE': [],  # Geo-political entity
            'DATE': [],
            'PRODUCT': [],
            'MONEY': [],
            'CARDINAL': []
        }
        
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text)
        
        return entities
    
    def extract_noun_chunks(self, text: str) -> List[str]:
        """
        Extract noun phrases from text
        
        Args:
            text: Input text
            
        Returns:
            List of noun chunks
        """
        doc = self.nlp(text)
        return [chunk.text for chunk in doc.noun_chunks]
    
    def extract_dependency_structure(self, text: str) -> List[Tuple[str, str, str]]:
        """
        Extract dependency parse structure
        
        Args:
            text: Input text
            
        Returns:
            List of (token, dependency, head) tuples
        """
        doc = self.nlp(text)
        return [(token.text, token.dep_, token.head.text) for token in doc]
    
    def preprocess(self, text: str, level: str = 'full') -> Dict:
        """
        Complete preprocessing pipeline
        
        Args:
            text: Input text
            level: Preprocessing level ('basic', 'standard', 'full')
            
        Returns:
            Dictionary with processed text and features
        """
        # Basic cleaning
        cleaned_text = self.clean_text(text)
        
        if level == 'basic':
            return {'text': cleaned_text}
        
        # Expand abbreviations
        cleaned_text = self.expand_abbreviations(cleaned_text)
        
        # Lemmatization
        if self.config.get('lemmatize', True):
            lemmatized_text = self.lemmatize(cleaned_text)
        else:
            lemmatized_text = cleaned_text
        
        if level == 'standard':
            return {'text': lemmatized_text}
        
        # Full processing with NLP features
        result = {
            'text': lemmatized_text,
            'cleaned_text': cleaned_text,
            'tokens': self.tokenize(cleaned_text),
            'pos_features': self.extract_pos_features(cleaned_text),
            'entities': self.extract_entities(cleaned_text),
            'noun_chunks': self.extract_noun_chunks(cleaned_text),
            'dependencies': self.extract_dependency_structure(cleaned_text)
        }
        
        return result
    
    def preprocess_question_pair(self, q1: str, q2: str, level: str = 'standard') -> Tuple[Dict, Dict]:
        """
        Preprocess a question pair
        
        Args:
            q1: First question
            q2: Second question
            level: Preprocessing level
            
        Returns:
            Tuple of preprocessed question dictionaries
        """
        return self.preprocess(q1, level), self.preprocess(q2, level)


def validate_question(question: str, min_length: int = 3, max_length: int = 100) -> bool:
    """
    Validate question meets basic requirements
    
    Args:
        question: Question text
        min_length: Minimum number of words
        max_length: Maximum number of words
        
    Returns:
        True if valid, False otherwise
    """
    if not question or not isinstance(question, str):
        return False
    
    words = question.split()
    if len(words) < min_length or len(words) > max_length:
        return False
    
    return True


# Example usage
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = QuestionPreprocessor({
        'lowercase': True,
        'lemmatize': True,
        'remove_urls': True
    })
    
    # Test questions
    q1 = "What is the best way to learn Machine Learning?"
    q2 = "How can I learn ML effectively?"
    
    # Preprocess
    q1_processed, q2_processed = preprocessor.preprocess_question_pair(q1, q2, level='full')
    
    print("Question 1 processed:")
    print(f"Text: {q1_processed['text']}")
    print(f"POS features: {q1_processed['pos_features']}")
    print(f"Entities: {q1_processed['entities']}")
    print()
    
    print("Question 2 processed:")
    print(f"Text: {q2_processed['text']}")
    print(f"POS features: {q2_processed['pos_features']}")
    print(f"Entities: {q2_processed['entities']}")
