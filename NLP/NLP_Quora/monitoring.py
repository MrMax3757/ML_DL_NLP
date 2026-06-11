"""
Monitoring Module for Quora Duplicate Question Detection
Prometheus metrics, alerting, and performance tracking
"""

from prometheus_client import Counter, Histogram, Gauge, Summary, start_http_server
import time
import logging
from typing import Dict
from datetime import datetime
import psycopg2
from config import DATABASE_CONFIG, MONITORING_CONFIG

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define Prometheus metrics
prediction_counter = Counter(
    'quora_duplicate_predictions_total',
    'Total number of predictions made',
    ['result', 'source']
)

prediction_latency = Histogram(
    'quora_duplicate_prediction_latency_seconds',
    'Time taken for prediction',
    buckets=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
)

model_accuracy = Gauge(
    'quora_duplicate_model_accuracy',
    'Current model accuracy'
)

cache_hit_rate = Gauge(
    'quora_duplicate_cache_hit_rate',
    'Cache hit rate percentage'
)

error_counter = Counter(
    'quora_duplicate_errors_total',
    'Total number of errors',
    ['error_type']
)

active_users = Gauge(
    'quora_duplicate_active_users',
    'Number of active users'
)

duplicate_rate = Gauge(
    'quora_duplicate_rate',
    'Percentage of questions flagged as duplicates'
)


class MetricsCollector:
    """
    Collect and expose metrics for monitoring
    """
    
    def __init__(self):
        self.db_conn = None
        self._connect_database()
    
    def _connect_database(self):
        """Connect to PostgreSQL"""
        try:
            self.db_conn = psycopg2.connect(
                host=DATABASE_CONFIG['postgres']['host'],
                port=DATABASE_CONFIG['postgres']['port'],
                database=DATABASE_CONFIG['postgres']['database'],
                user=DATABASE_CONFIG['postgres']['user'],
                password=DATABASE_CONFIG['postgres']['password']
            )
            logger.info("Connected to PostgreSQL for metrics")
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
    
    def record_prediction(self, result: str, source: str, latency: float):
        """
        Record a prediction
        
        Args:
            result: 'duplicate' or 'not_duplicate'
            source: 'cache' or 'model'
            latency: Processing time in seconds
        """
        prediction_counter.labels(result=result, source=source).inc()
        prediction_latency.observe(latency)
    
    def record_error(self, error_type: str):
        """
        Record an error
        
        Args:
            error_type: Type of error that occurred
        """
        error_counter.labels(error_type=error_type).inc()
    
    def update_model_accuracy(self):
        """Update model accuracy metric from database"""
        if self.db_conn is None:
            return
        
        try:
            cursor = self.db_conn.cursor()
            
            # Get recent predictions with user feedback
            query = """
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN prediction = user_feedback THEN 1 ELSE 0 END) as correct
            FROM predictions
            WHERE user_feedback IS NOT NULL
            AND created_at > NOW() - INTERVAL '7 days'
            """
            
            cursor.execute(query)
            result = cursor.fetchone()
            
            if result and result[0] > 0:
                accuracy = result[1] / result[0]
                model_accuracy.set(accuracy)
                logger.info(f"Model accuracy updated: {accuracy:.4f}")
            
            cursor.close()
            
        except Exception as e:
            logger.error(f"Error updating accuracy: {e}")
    
    def update_cache_metrics(self):
        """Update cache hit rate"""
        if self.db_conn is None:
            return
        
        try:
            cursor = self.db_conn.cursor()
            
            query = """
            SELECT 
                COUNT(CASE WHEN source = 'cache' THEN 1 END) as cache_hits,
                COUNT(CASE WHEN source = 'model' THEN 1 END) as cache_misses
            FROM predictions
            WHERE created_at > NOW() - INTERVAL '1 hour'
            """
            
            cursor.execute(query)
            result = cursor.fetchone()
            
            if result:
                hits, misses = result
                total = hits + misses
                if total > 0:
                    hit_rate = (hits / total) * 100
                    cache_hit_rate.set(hit_rate)
                    logger.info(f"Cache hit rate: {hit_rate:.2f}%")
            
            cursor.close()
            
        except Exception as e:
            logger.error(f"Error updating cache metrics: {e}")
    
    def update_duplicate_rate(self):
        """Update duplicate detection rate"""
        if self.db_conn is None:
            return
        
        try:
            cursor = self.db_conn.cursor()
            
            query = """
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) as duplicates
            FROM predictions
            WHERE created_at > NOW() - INTERVAL '24 hours'
            """
            
            cursor.execute(query)
            result = cursor.fetchone()
            
            if result and result[0] > 0:
                dup_rate = (result[1] / result[0]) * 100
                duplicate_rate.set(dup_rate)
                logger.info(f"Duplicate rate: {dup_rate:.2f}%")
            
            cursor.close()
            
        except Exception as e:
            logger.error(f"Error updating duplicate rate: {e}")
    
    def collect_all_metrics(self):
        """Collect all metrics periodically"""
        self.update_model_accuracy()
        self.update_cache_metrics()
        self.update_duplicate_rate()
    
    def close(self):
        """Close database connection"""
        if self.db_conn:
            self.db_conn.close()


class AlertManager:
    """
    Manage alerts based on metric thresholds
    """
    
    def __init__(self, thresholds: Dict = None):
        self.thresholds = thresholds or MONITORING_CONFIG['alert_thresholds']
    
    def check_accuracy_alert(self, accuracy: float):
        """
        Check if accuracy is below threshold
        
        Args:
            accuracy: Current model accuracy
        """
        if accuracy < self.thresholds['min_accuracy']:
            self.send_alert(
                severity='critical',
                message=f"Model accuracy dropped to {accuracy:.4f}, below threshold {self.thresholds['min_accuracy']}"
            )
    
    def check_latency_alert(self, latency_ms: float):
        """
        Check if latency is above threshold
        
        Args:
            latency_ms: Current latency in milliseconds
        """
        if latency_ms > self.thresholds['max_latency_ms']:
            self.send_alert(
                severity='warning',
                message=f"Prediction latency is {latency_ms:.2f}ms, above threshold {self.thresholds['max_latency_ms']}ms"
            )
    
    def check_error_rate_alert(self, error_rate: float):
        """
        Check if error rate is above threshold
        
        Args:
            error_rate: Current error rate (0-1)
        """
        if error_rate > self.thresholds['max_error_rate']:
            self.send_alert(
                severity='critical',
                message=f"Error rate is {error_rate:.4f}, above threshold {self.thresholds['max_error_rate']}"
            )
    
    def send_alert(self, severity: str, message: str):
        """
        Send alert notification
        
        Args:
            severity: Alert severity level
            message: Alert message
        """
        alert_data = {
            'timestamp': datetime.now().isoformat(),
            'severity': severity,
            'message': message
        }
        
        # Log alert
        if severity == 'critical':
            logger.critical(f"ALERT: {message}")
        elif severity == 'warning':
            logger.warning(f"ALERT: {message}")
        else:
            logger.info(f"ALERT: {message}")
        
        # In production, would integrate with:
        # - PagerDuty
        # - Slack
        # - Email
        # - SMS
        
        # Example: Send to Slack
        # slack_client.send_message(channel='#alerts', message=message)


def start_metrics_server(port: int = 9090):
    """
    Start Prometheus metrics server
    
    Args:
        port: Port to expose metrics on
    """
    start_http_server(port)
    logger.info(f"Metrics server started on port {port}")
    logger.info(f"Metrics available at http://localhost:{port}/metrics")


def run_metrics_collection_loop(interval: int = 60):
    """
    Run continuous metrics collection
    
    Args:
        interval: Collection interval in seconds
    """
    collector = MetricsCollector()
    alert_manager = AlertManager()
    
    logger.info(f"Starting metrics collection loop (interval: {interval}s)")
    
    try:
        while True:
            try:
                # Collect metrics
                collector.collect_all_metrics()
                
                # Check for alerts
                # (Would get current values from metrics)
                
                # Sleep until next collection
                time.sleep(interval)
                
            except KeyboardInterrupt:
                logger.info("Metrics collection stopped by user")
                break
            except Exception as e:
                logger.error(f"Error in metrics collection: {e}")
                time.sleep(interval)
    
    finally:
        collector.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Metrics collection service')
    parser.add_argument('--port', type=int, default=9090, help='Metrics server port')
    parser.add_argument('--interval', type=int, default=60, help='Collection interval (seconds)')
    
    args = parser.parse_args()
    
    # Start metrics server
    start_metrics_server(args.port)
    
    # Run collection loop
    run_metrics_collection_loop(args.interval)
