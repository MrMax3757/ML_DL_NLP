-- ================================================================
-- Quora Duplicate Question Detection Database Schema
-- PostgreSQL 14+
-- ================================================================

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ================================================================
-- TABLE: questions
-- Stores all questions posted on the platform
-- ================================================================

CREATE TABLE IF NOT EXISTS questions (
    question_id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL,
    question_text TEXT NOT NULL,
    cleaned_text TEXT,
    embedding VECTOR(384),  -- For Sentence-BERT embeddings
    
    -- Status flags
    is_active BOOLEAN DEFAULT TRUE,
    is_merged BOOLEAN DEFAULT FALSE,
    merged_into_id BIGINT REFERENCES questions(question_id),
    
    -- Processing status
    processed BOOLEAN DEFAULT FALSE,
    processed_at TIMESTAMP,
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Indexes
    CONSTRAINT check_text_length CHECK (LENGTH(question_text) >= 3)
);

CREATE INDEX idx_questions_user_id ON questions(user_id);
CREATE INDEX idx_questions_created_at ON questions(created_at DESC);
CREATE INDEX idx_questions_processed ON questions(processed) WHERE NOT processed;
CREATE INDEX idx_questions_active ON questions(is_active) WHERE is_active;

-- Full-text search index
CREATE INDEX idx_questions_fulltext ON questions USING gin(to_tsvector('english', question_text));

COMMENT ON TABLE questions IS 'Stores all questions posted on the platform';

-- ================================================================
-- TABLE: duplicate_candidates
-- Stores potential duplicate question pairs
-- ================================================================

CREATE TABLE IF NOT EXISTS duplicate_candidates (
    id BIGSERIAL PRIMARY KEY,
    question1_id BIGINT NOT NULL REFERENCES questions(question_id),
    question2_id BIGINT NOT NULL REFERENCES questions(question_id),
    
    -- Similarity scores
    similarity_score DECIMAL(5, 4) NOT NULL CHECK (similarity_score >= 0 AND similarity_score <= 1),
    
    -- Detection method
    detection_method VARCHAR(50) DEFAULT 'model',  -- 'model', 'user_report', 'batch'
    model_version VARCHAR(50),
    
    -- Status
    status VARCHAR(20) DEFAULT 'pending_review',  -- 'pending_review', 'confirmed', 'rejected', 'auto_merged'
    reviewed_by BIGINT,
    reviewed_at TIMESTAMP,
    
    -- Timestamps
    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Ensure question1_id < question2_id to avoid duplicates
    CONSTRAINT check_question_order CHECK (question1_id < question2_id),
    CONSTRAINT unique_pair UNIQUE (question1_id, question2_id)
);

CREATE INDEX idx_duplicates_status ON duplicate_candidates(status);
CREATE INDEX idx_duplicates_similarity ON duplicate_candidates(similarity_score DESC);
CREATE INDEX idx_duplicates_detected_at ON duplicate_candidates(detected_at DESC);

COMMENT ON TABLE duplicate_candidates IS 'Stores potential duplicate question pairs for review';

-- ================================================================
-- TABLE: predictions
-- Logs all API predictions for analytics and model improvement
-- ================================================================

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    
    -- Questions (can be NULL if not stored in questions table yet)
    question1_id BIGINT REFERENCES questions(question_id),
    question2_id BIGINT REFERENCES questions(question_id),
    question1_text TEXT,
    question2_text TEXT,
    
    -- Prediction
    prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
    confidence DECIMAL(5, 4) NOT NULL,
    model_version VARCHAR(50),
    
    -- Performance metrics
    source VARCHAR(20),  -- 'cache' or 'model'
    processing_time_ms DECIMAL(8, 2),
    
    -- User feedback
    user_feedback INTEGER CHECK (user_feedback IN (0, 1)),
    feedback_timestamp TIMESTAMP,
    
    -- Context
    user_id BIGINT,
    ip_address INET,
    user_agent TEXT,
    
    -- Timestamp
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_predictions_created_at ON predictions(created_at DESC);
CREATE INDEX idx_predictions_user_feedback ON predictions(user_feedback) WHERE user_feedback IS NOT NULL;
CREATE INDEX idx_predictions_source ON predictions(source);

-- Partition by month for better performance
CREATE TABLE predictions_y2026m04 PARTITION OF predictions
    FOR VALUES FROM ('2026-04-01') TO ('2026-05-01');

COMMENT ON TABLE predictions IS 'Logs all API predictions for analytics';

-- ================================================================
-- TABLE: user_feedback
-- Stores explicit user feedback on duplicate suggestions
-- ================================================================

CREATE TABLE IF NOT EXISTS user_feedback (
    feedback_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    
    -- Reference
    question_pair_id VARCHAR(100),
    question1_id BIGINT REFERENCES questions(question_id),
    question2_id BIGINT REFERENCES questions(question_id),
    
    -- Feedback
    is_duplicate BOOLEAN NOT NULL,
    feedback_type VARCHAR(20),  -- 'explicit', 'implicit', 'moderator'
    confidence INTEGER CHECK (confidence BETWEEN 1 AND 5),
    
    -- User
    user_id BIGINT,
    
    -- Timestamp
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_feedback_created_at ON user_feedback(created_at DESC);
CREATE INDEX idx_feedback_user_id ON user_feedback(user_id);

COMMENT ON TABLE user_feedback IS 'Stores user feedback for model improvement';

-- ================================================================
-- TABLE: model_versions
-- Tracks different model versions and their performance
-- ================================================================

CREATE TABLE IF NOT EXISTS model_versions (
    version_id SERIAL PRIMARY KEY,
    version_name VARCHAR(50) UNIQUE NOT NULL,
    
    -- Model details
    model_type VARCHAR(50),  -- 'xgboost', 'sbert', 'ensemble'
    model_path TEXT,
    config JSONB,
    
    -- Performance metrics
    accuracy DECIMAL(5, 4),
    precision_score DECIMAL(5, 4),
    recall DECIMAL(5, 4),
    f1_score DECIMAL(5, 4),
    roc_auc DECIMAL(5, 4),
    
    -- Status
    is_active BOOLEAN DEFAULT FALSE,
    deployment_status VARCHAR(20),  -- 'training', 'testing', 'staging', 'production', 'deprecated'
    
    -- Timestamps
    trained_at TIMESTAMP,
    deployed_at TIMESTAMP,
    deprecated_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_model_versions_active ON model_versions(is_active) WHERE is_active;

COMMENT ON TABLE model_versions IS 'Tracks model versions and performance';

-- ================================================================
-- TABLE: api_metrics
-- Stores API performance metrics over time
-- ================================================================

CREATE TABLE IF NOT EXISTS api_metrics (
    metric_id BIGSERIAL PRIMARY KEY,
    
    -- Time bucket (1 minute intervals)
    time_bucket TIMESTAMP NOT NULL,
    
    -- Request metrics
    total_requests INTEGER DEFAULT 0,
    successful_requests INTEGER DEFAULT 0,
    failed_requests INTEGER DEFAULT 0,
    
    -- Cache metrics
    cache_hits INTEGER DEFAULT 0,
    cache_misses INTEGER DEFAULT 0,
    
    -- Latency metrics (in milliseconds)
    avg_latency DECIMAL(8, 2),
    p50_latency DECIMAL(8, 2),
    p95_latency DECIMAL(8, 2),
    p99_latency DECIMAL(8, 2),
    
    -- Prediction metrics
    duplicates_detected INTEGER DEFAULT 0,
    
    CONSTRAINT unique_time_bucket UNIQUE (time_bucket)
);

CREATE INDEX idx_api_metrics_time_bucket ON api_metrics(time_bucket DESC);

COMMENT ON TABLE api_metrics IS 'API performance metrics aggregated by time';

-- ================================================================
-- TABLE: batch_jobs
-- Tracks batch processing jobs
-- ================================================================

CREATE TABLE IF NOT EXISTS batch_jobs (
    job_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    
    -- Job details
    job_type VARCHAR(50),  -- 'duplicate_detection', 'model_training', 'data_migration'
    status VARCHAR(20),  -- 'pending', 'running', 'completed', 'failed'
    
    -- Statistics
    total_items INTEGER,
    processed_items INTEGER DEFAULT 0,
    failed_items INTEGER DEFAULT 0,
    duplicates_found INTEGER,
    
    -- Performance
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    duration_seconds INTEGER,
    
    -- Error handling
    error_message TEXT,
    error_traceback TEXT,
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_batch_jobs_status ON batch_jobs(status);
CREATE INDEX idx_batch_jobs_created_at ON batch_jobs(created_at DESC);

COMMENT ON TABLE batch_jobs IS 'Tracks batch processing jobs';

-- ================================================================
-- VIEWS
-- ================================================================

-- View: Recent duplicate detections
CREATE OR REPLACE VIEW recent_duplicates AS
SELECT 
    dc.id,
    q1.question_text as question1,
    q2.question_text as question2,
    dc.similarity_score,
    dc.status,
    dc.detected_at
FROM duplicate_candidates dc
JOIN questions q1 ON dc.question1_id = q1.question_id
JOIN questions q2 ON dc.question2_id = q2.question_id
WHERE dc.detected_at > CURRENT_TIMESTAMP - INTERVAL '7 days'
ORDER BY dc.detected_at DESC;

-- View: Model performance over time
CREATE OR REPLACE VIEW model_performance AS
SELECT 
    DATE(created_at) as date,
    COUNT(*) as total_predictions,
    AVG(CASE WHEN prediction = user_feedback THEN 1.0 ELSE 0.0 END) as accuracy,
    COUNT(CASE WHEN user_feedback IS NOT NULL THEN 1 END) as feedback_count
FROM predictions
WHERE user_feedback IS NOT NULL
GROUP BY DATE(created_at)
ORDER BY date DESC;

-- View: API health metrics
CREATE OR REPLACE VIEW api_health AS
SELECT 
    time_bucket,
    total_requests,
    ROUND((successful_requests::DECIMAL / NULLIF(total_requests, 0) * 100), 2) as success_rate,
    ROUND((cache_hits::DECIMAL / NULLIF(cache_hits + cache_misses, 0) * 100), 2) as cache_hit_rate,
    avg_latency,
    p95_latency
FROM api_metrics
WHERE time_bucket > CURRENT_TIMESTAMP - INTERVAL '1 hour'
ORDER BY time_bucket DESC;

-- ================================================================
-- FUNCTIONS
-- ================================================================

-- Function: Update updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Trigger: Auto-update updated_at for questions
CREATE TRIGGER update_questions_updated_at BEFORE UPDATE ON questions
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Function: Calculate cache hit rate
CREATE OR REPLACE FUNCTION calculate_cache_hit_rate(time_interval INTERVAL)
RETURNS DECIMAL AS $$
DECLARE
    hit_rate DECIMAL;
BEGIN
    SELECT 
        ROUND((SUM(cache_hits)::DECIMAL / NULLIF(SUM(cache_hits + cache_misses), 0) * 100), 2)
    INTO hit_rate
    FROM api_metrics
    WHERE time_bucket > CURRENT_TIMESTAMP - time_interval;
    
    RETURN COALESCE(hit_rate, 0);
END;
$$ LANGUAGE plpgsql;

-- ================================================================
-- SEED DATA (Optional - for testing)
-- ================================================================

-- Insert sample model version
INSERT INTO model_versions (
    version_name, model_type, accuracy, precision_score, recall, f1_score, roc_auc,
    is_active, deployment_status, trained_at, deployed_at
) VALUES (
    'v1.0-ensemble', 'ensemble', 0.92, 0.89, 0.85, 0.87, 0.94,
    TRUE, 'production', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
) ON CONFLICT (version_name) DO NOTHING;

-- ================================================================
-- PERMISSIONS (Adjust based on your user roles)
-- ================================================================

-- Create application user
-- CREATE USER quora_app WITH PASSWORD 'your_secure_password';

-- Grant permissions
-- GRANT CONNECT ON DATABASE quora_duplicates TO quora_app;
-- GRANT USAGE ON SCHEMA public TO quora_app;
-- GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO quora_app;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO quora_app;

-- ================================================================
-- MAINTENANCE QUERIES
-- ================================================================

-- Delete old predictions (keep 90 days)
-- DELETE FROM predictions WHERE created_at < CURRENT_TIMESTAMP - INTERVAL '90 days';

-- Vacuum and analyze
-- VACUUM ANALYZE;

-- Reindex
-- REINDEX DATABASE quora_duplicates;

COMMENT ON DATABASE quora_duplicates IS 'Database for Quora duplicate question detection system';
