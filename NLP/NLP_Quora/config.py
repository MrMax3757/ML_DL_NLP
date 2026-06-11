"""
Configuration file for Quora Duplicate Question Detection System
"""

import os
from pathlib import Path

# ==================== PROJECT PATHS ====================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODEL_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ==================== DATA CONFIGURATION ====================
DATA_CONFIG = {
    "train_path": DATA_DIR / "train.csv",
    "val_path": DATA_DIR / "val.csv",
    "test_path": DATA_DIR / "test.csv",
    "raw_data_path": DATA_DIR / "quora_questions.csv",
    "train_split": 0.7,
    "val_split": 0.15,
    "test_split": 0.15,
    "random_seed": 42
}

# ==================== PREPROCESSING CONFIGURATION ====================
PREPROCESSING_CONFIG = {
    "lowercase": True,
    "remove_urls": True,
    "remove_emails": True,
    "normalize_numbers": True,
    "expand_contractions": True,
    "lemmatize": True,
    "remove_stopwords": False,  # Keep stopwords for deep learning
    "min_question_length": 3,
    "max_question_length": 100
}

# ==================== FEATURE ENGINEERING CONFIGURATION ====================
FEATURE_CONFIG = {
    "use_lexical_features": True,
    "use_fuzzy_features": True,
    "use_tfidf_features": True,
    "use_word2vec_features": True,
    "use_sbert_features": True,
    "use_entity_features": True,
    "use_pos_features": True,
    
    # TF-IDF settings
    "tfidf_max_features": 5000,
    "tfidf_min_df": 3,
    "tfidf_max_df": 0.9,
    "tfidf_ngram_range": (1, 2),
    
    # Word2Vec settings
    "word2vec_model": "word2vec-google-news-300",
    
    # Sentence-BERT settings
    "sbert_model": "all-MiniLM-L6-v2"
}

# ==================== MODEL CONFIGURATION ====================
MODEL_CONFIG = {
    # XGBoost
    "xgboost": {
        "max_depth": 7,
        "learning_rate": 0.1,
        "n_estimators": 1000,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "early_stopping_rounds": 50
    },
    
    # Random Forest
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 5,
        "class_weight": "balanced",
        "random_state": 42
    },
    
    # Logistic Regression
    "logistic_regression": {
        "C": 1.0,
        "class_weight": "balanced",
        "max_iter": 1000,
        "random_state": 42
    },
    
    # BERT
    "bert": {
        "model_name": "bert-base-uncased",
        "max_length": 128,
        "batch_size": 16,
        "learning_rate": 2e-5,
        "epochs": 3,
        "warmup_steps": 500
    },
    
    # Sentence-BERT
    "sbert": {
        "model_name": "all-MiniLM-L6-v2",
        "batch_size": 16,
        "epochs": 4,
        "warmup_steps": 100,
        "similarity_threshold": 0.85
    },
    
    # Ensemble
    "ensemble": {
        "xgboost_weight": 0.3,
        "sbert_weight": 0.4,
        "bert_weight": 0.3,
        "threshold": 0.5
    }
}

# ==================== API CONFIGURATION ====================
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "workers": 4,
    "reload": False,
    "log_level": "info",
    "cors_origins": ["*"],
    "rate_limit": 100,  # requests per minute
    "cache_ttl": 3600,  # 1 hour in seconds
    "max_batch_size": 100
}

# ==================== DATABASE CONFIGURATION ====================
DATABASE_CONFIG = {
    "postgres": {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": os.getenv("POSTGRES_PORT", 5432),
        "database": os.getenv("POSTGRES_DB", "quora_duplicates"),
        "user": os.getenv("POSTGRES_USER", "postgres"),
        "password": os.getenv("POSTGRES_PASSWORD", "password")
    },
    
    "redis": {
        "host": os.getenv("REDIS_HOST", "localhost"),
        "port": os.getenv("REDIS_PORT", 6379),
        "db": 0,
        "decode_responses": True
    },
    
    "elasticsearch": {
        "hosts": [os.getenv("ELASTICSEARCH_HOST", "localhost:9200")],
        "index_name": "questions"
    }
}

# ==================== MONITORING CONFIGURATION ====================
MONITORING_CONFIG = {
    "prometheus_port": 9090,
    "grafana_port": 3000,
    "log_level": "INFO",
    "metrics_prefix": "quora_duplicate",
    
    # Alert thresholds
    "alert_thresholds": {
        "min_accuracy": 0.85,
        "max_latency_ms": 200,
        "max_error_rate": 0.05,
        "min_cache_hit_rate": 0.60
    }
}

# ==================== DEPLOYMENT CONFIGURATION ====================
DEPLOYMENT_CONFIG = {
    "environment": os.getenv("ENVIRONMENT", "development"),  # development, staging, production
    "model_version": "v1.0",
    "ab_test_enabled": True,
    "ab_test_percentage": 10,  # % of traffic to new model
    "canary_deployment": True,
    "rollback_threshold": 0.02  # Max accuracy drop before rollback
}

# ==================== LOGGING CONFIGURATION ====================
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "level": "INFO",
        },
        "file": {
            "class": "logging.FileHandler",
            "filename": LOGS_DIR / "app.log",
            "formatter": "standard",
            "level": "DEBUG",
        },
    },
    "root": {
        "handlers": ["console", "file"],
        "level": "INFO",
    },
}

# ==================== EVALUATION METRICS ====================
EVALUATION_CONFIG = {
    "metrics": [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ],
    "target_metrics": {
        "accuracy": 0.90,
        "precision": 0.85,
        "recall": 0.80,
        "f1_score": 0.82,
        "roc_auc": 0.90
    }
}
