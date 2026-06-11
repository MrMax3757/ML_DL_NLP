"""
FastAPI Application for Quora Duplicate Question Detection
Real-time inference API with caching and monitoring
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from typing import Optional, List, Dict
import redis
import hashlib
import time
import logging
from datetime import datetime
import numpy as np

# Import our modules
from preprocessing import QuestionPreprocessor
from feature_extraction import FeatureExtractor
from models import SentenceBERTModel, XGBoostModel, EnsembleModel
from config import API_CONFIG, DATABASE_CONFIG, PREPROCESSING_CONFIG, FEATURE_CONFIG

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Quora Duplicate Question Detection API",
    description="API for detecting duplicate questions using NLP and ML",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=API_CONFIG.get('cors_origins', ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Redis cache
try:
    cache = redis.Redis(
        host=DATABASE_CONFIG['redis']['host'],
        port=DATABASE_CONFIG['redis']['port'],
        db=DATABASE_CONFIG['redis']['db'],
        decode_responses=True
    )
    cache.ping()
    logger.info("Redis cache connected successfully")
except Exception as e:
    logger.warning(f"Redis connection failed: {e}. Continuing without cache.")
    cache = None

# Initialize models and preprocessor
preprocessor = QuestionPreprocessor(PREPROCESSING_CONFIG)
feature_extractor = FeatureExtractor(FEATURE_CONFIG)
sbert_model = SentenceBERTModel({'model_name': 'all-MiniLM-L6-v2', 'similarity_threshold': 0.85})

# Load pre-trained models (would be loaded from disk in production)
# xgboost_model = XGBoostModel()
# xgboost_model.load('models/xgboost_model.pkl')

# Request/Response Models
class QuestionPair(BaseModel):
    """Request model for question pair"""
    question1: str
    question2: str
    
    @validator('question1', 'question2')
    def validate_question(cls, v):
        if not v or len(v.strip()) < 3:
            raise ValueError('Question must be at least 3 characters long')
        if len(v) > 500:
            raise ValueError('Question must be less than 500 characters')
        return v.strip()


class PredictionResponse(BaseModel):
    """Response model for prediction"""
    is_duplicate: int
    confidence: float
    similarity_score: float
    source: str
    processing_time_ms: float
    question1_cleaned: str
    question2_cleaned: str


class BatchQuestionPair(BaseModel):
    """Request model for batch predictions"""
    pairs: List[QuestionPair]
    
    @validator('pairs')
    def validate_batch_size(cls, v):
        max_batch = API_CONFIG.get('max_batch_size', 100)
        if len(v) > max_batch:
            raise ValueError(f'Batch size must not exceed {max_batch}')
        return v


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    model_loaded: bool
    cache_available: bool


class SimilarQuestionsRequest(BaseModel):
    """Request for finding similar questions"""
    question: str
    top_k: int = 5
    threshold: float = 0.75


# Helper functions
def get_cache_key(q1: str, q2: str) -> str:
    """Generate cache key for question pair"""
    # Sort questions to handle order independence
    questions = sorted([q1.lower().strip(), q2.lower().strip()])
    combined = f"{questions[0]}||{questions[1]}"
    return hashlib.md5(combined.encode()).hexdigest()


def get_from_cache(cache_key: str) -> Optional[Dict]:
    """Get prediction from cache"""
    if cache is None:
        return None
    
    try:
        cached_data = cache.get(cache_key)
        if cached_data:
            import json
            return json.loads(cached_data)
    except Exception as e:
        logger.error(f"Cache get error: {e}")
    
    return None


def save_to_cache(cache_key: str, data: Dict, ttl: int = 3600):
    """Save prediction to cache"""
    if cache is None:
        return
    
    try:
        import json
        cache.setex(cache_key, ttl, json.dumps(data))
    except Exception as e:
        logger.error(f"Cache save error: {e}")


def log_prediction(q1: str, q2: str, prediction: int, confidence: float, latency: float):
    """Log prediction for analytics"""
    log_data = {
        'timestamp': datetime.now().isoformat(),
        'question1': q1,
        'question2': q2,
        'prediction': prediction,
        'confidence': confidence,
        'latency_ms': latency
    }
    logger.info(f"Prediction: {log_data}")
    
    # In production, would send to analytics pipeline
    # analytics_queue.send(log_data)


# API Endpoints
@app.get("/", response_model=Dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Quora Duplicate Question Detection API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "batch_predict": "/batch_predict",
            "health": "/health",
            "similar": "/similar"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=sbert_model is not None,
        cache_available=cache is not None
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_duplicate(
    pair: QuestionPair,
    background_tasks: BackgroundTasks
):
    """
    Predict if two questions are duplicates
    
    Args:
        pair: Question pair to compare
        
    Returns:
        Prediction with confidence score
    """
    start_time = time.time()
    
    try:
        # Check cache first
        cache_key = get_cache_key(pair.question1, pair.question2)
        cached_result = get_from_cache(cache_key)
        
        if cached_result:
            cached_result['source'] = 'cache'
            cached_result['processing_time_ms'] = (time.time() - start_time) * 1000
            return PredictionResponse(**cached_result)
        
        # Preprocess questions
        q1_processed = preprocessor.preprocess(pair.question1, level='standard')
        q2_processed = preprocessor.preprocess(pair.question2, level='standard')
        
        q1_clean = q1_processed['text']
        q2_clean = q2_processed['text']
        
        # Make prediction using Sentence-BERT
        prediction, similarity = sbert_model.predict(q1_clean, q2_clean)
        
        # Prepare response
        result = {
            'is_duplicate': int(prediction),
            'confidence': float(similarity),
            'similarity_score': float(similarity),
            'source': 'model',
            'processing_time_ms': (time.time() - start_time) * 1000,
            'question1_cleaned': q1_clean,
            'question2_cleaned': q2_clean
        }
        
        # Cache result
        background_tasks.add_task(
            save_to_cache,
            cache_key,
            result,
            API_CONFIG.get('cache_ttl', 3600)
        )
        
        # Log prediction
        background_tasks.add_task(
            log_prediction,
            pair.question1,
            pair.question2,
            prediction,
            similarity,
            result['processing_time_ms']
        )
        
        return PredictionResponse(**result)
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/batch_predict")
async def batch_predict(batch: BatchQuestionPair):
    """
    Predict for multiple question pairs in batch
    
    Args:
        batch: List of question pairs
        
    Returns:
        List of predictions
    """
    start_time = time.time()
    
    try:
        results = []
        
        for pair in batch.pairs:
            # Preprocess
            q1_processed = preprocessor.preprocess(pair.question1, level='standard')
            q2_processed = preprocessor.preprocess(pair.question2, level='standard')
            
            # Predict
            prediction, similarity = sbert_model.predict(
                q1_processed['text'],
                q2_processed['text']
            )
            
            results.append({
                'question1': pair.question1,
                'question2': pair.question2,
                'is_duplicate': int(prediction),
                'confidence': float(similarity)
            })
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            'predictions': results,
            'total_pairs': len(results),
            'processing_time_ms': processing_time,
            'avg_time_per_pair_ms': processing_time / len(results) if results else 0
        }
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post("/similar")
async def find_similar_questions(request: SimilarQuestionsRequest):
    """
    Find similar questions from database
    
    Args:
        request: Question and search parameters
        
    Returns:
        List of similar questions with similarity scores
    """
    # This would integrate with Elasticsearch in production
    # For now, return a placeholder
    
    return {
        "query": request.question,
        "similar_questions": [
            {
                "question": "Sample similar question 1",
                "similarity": 0.87,
                "question_id": "q123"
            },
            {
                "question": "Sample similar question 2",
                "similarity": 0.82,
                "question_id": "q456"
            }
        ],
        "total_found": 2,
        "threshold": request.threshold
    }


@app.post("/feedback")
async def submit_feedback(
    question_pair_id: str,
    is_duplicate: bool,
    user_id: Optional[str] = None
):
    """
    Submit user feedback for model improvement
    
    Args:
        question_pair_id: ID of the question pair
        is_duplicate: User's annotation
        user_id: Optional user identifier
        
    Returns:
        Feedback confirmation
    """
    feedback_data = {
        'timestamp': datetime.now().isoformat(),
        'question_pair_id': question_pair_id,
        'is_duplicate': is_duplicate,
        'user_id': user_id
    }
    
    logger.info(f"Feedback received: {feedback_data}")
    
    # In production, would save to database for retraining
    # feedback_db.save(feedback_data)
    
    return {
        "status": "success",
        "message": "Feedback recorded successfully",
        "feedback_id": hashlib.md5(str(feedback_data).encode()).hexdigest()
    }


@app.get("/metrics")
async def get_metrics():
    """
    Get API metrics (for Prometheus scraping)
    
    Returns:
        Metrics in Prometheus format
    """
    # This would integrate with Prometheus in production
    metrics = {
        "predictions_total": 1000,
        "cache_hits": 650,
        "cache_misses": 350,
        "avg_latency_ms": 85,
        "error_count": 5
    }
    
    return metrics


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize resources on startup"""
    logger.info("Starting Quora Duplicate Detection API...")
    logger.info("Loading models...")
    
    # Pre-load models here in production
    # xgboost_model.load('models/xgboost_model.pkl')
    
    logger.info("API ready to serve requests")


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down API...")
    
    if cache:
        cache.close()
    
    logger.info("Shutdown complete")


# Run the application
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api:app",
        host=API_CONFIG.get('host', '0.0.0.0'),
        port=API_CONFIG.get('port', 8000),
        workers=API_CONFIG.get('workers', 4),
        reload=API_CONFIG.get('reload', False),
        log_level=API_CONFIG.get('log_level', 'info')
    )
