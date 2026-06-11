"""
Batch Processing Script for Quora Duplicate Question Detection
Runs nightly to find duplicates in newly posted questions
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime, timedelta
import logging
from tqdm import tqdm
import psycopg2
from elasticsearch import Elasticsearch

from preprocessing import QuestionPreprocessor
from models import SentenceBERTModel
from config import DATABASE_CONFIG

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler('logs/batch_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class BatchDuplicateDetector:
    """
    Batch processor for finding duplicate questions
    """
    
    def __init__(self, similarity_threshold: float = 0.85):
        """
        Initialize batch processor
        
        Args:
            similarity_threshold: Minimum similarity to consider as duplicate
        """
        self.threshold = similarity_threshold
        self.preprocessor = QuestionPreprocessor()
        self.model = SentenceBERTModel({'similarity_threshold': similarity_threshold})
        
        # Database connections
        self.db_conn = None
        self.es_client = None
        
        self._connect_databases()
    
    def _connect_databases(self):
        """Connect to PostgreSQL and Elasticsearch"""
        # PostgreSQL
        try:
            self.db_conn = psycopg2.connect(
                host=DATABASE_CONFIG['postgres']['host'],
                port=DATABASE_CONFIG['postgres']['port'],
                database=DATABASE_CONFIG['postgres']['database'],
                user=DATABASE_CONFIG['postgres']['user'],
                password=DATABASE_CONFIG['postgres']['password']
            )
            logger.info("Connected to PostgreSQL")
        except Exception as e:
            logger.error(f"PostgreSQL connection failed: {e}")
        
        # Elasticsearch
        try:
            self.es_client = Elasticsearch(
                hosts=DATABASE_CONFIG['elasticsearch']['hosts']
            )
            logger.info("Connected to Elasticsearch")
        except Exception as e:
            logger.error(f"Elasticsearch connection failed: {e}")
    
    def get_new_questions(self, hours: int = 24) -> pd.DataFrame:
        """
        Retrieve questions posted in the last N hours
        
        Args:
            hours: Number of hours to look back
            
        Returns:
            DataFrame with new questions
        """
        if self.db_conn is None:
            logger.error("No database connection")
            return pd.DataFrame()
        
        query = """
        SELECT question_id, question_text, created_at
        FROM questions
        WHERE created_at > NOW() - INTERVAL '%s hours'
        AND processed = FALSE
        ORDER BY created_at DESC
        """
        
        try:
            df = pd.read_sql_query(query, self.db_conn, params=(hours,))
            logger.info(f"Retrieved {len(df)} new questions")
            return df
        except Exception as e:
            logger.error(f"Error retrieving questions: {e}")
            return pd.DataFrame()
    
    def find_duplicates_pairwise(self, questions: List[str]) -> List[Dict]:
        """
        Find duplicates using pairwise comparison
        
        Args:
            questions: List of question texts
            
        Returns:
            List of duplicate pairs with similarity scores
        """
        logger.info("Computing embeddings...")
        embeddings = self.model.model.encode(questions, show_progress_bar=True)
        
        logger.info("Finding duplicates...")
        duplicates = []
        
        # Compute pairwise similarities
        from sklearn.metrics.pairwise import cosine_similarity
        similarity_matrix = cosine_similarity(embeddings)
        
        # Find pairs above threshold
        for i in range(len(similarity_matrix)):
            for j in range(i + 1, len(similarity_matrix)):
                if similarity_matrix[i][j] > self.threshold:
                    duplicates.append({
                        'question1_idx': i,
                        'question2_idx': j,
                        'similarity': float(similarity_matrix[i][j])
                    })
        
        logger.info(f"Found {len(duplicates)} duplicate pairs")
        return duplicates
    
    def find_duplicates_search(self, question: str, top_k: int = 10) -> List[Dict]:
        """
        Find duplicates using vector search in Elasticsearch
        
        Args:
            question: Question to search for
            top_k: Number of similar questions to retrieve
            
        Returns:
            List of similar questions with scores
        """
        if self.es_client is None:
            return []
        
        # Get question embedding
        embedding = self.model.model.encode(question).tolist()
        
        # Search in Elasticsearch
        try:
            response = self.es_client.search(
                index=DATABASE_CONFIG['elasticsearch']['index_name'],
                body={
                    "query": {
                        "script_score": {
                            "query": {"match_all": {}},
                            "script": {
                                "source": "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
                                "params": {"query_vector": embedding}
                            }
                        }
                    },
                    "size": top_k
                }
            )
            
            results = []
            for hit in response['hits']['hits']:
                similarity = hit['_score'] - 1.0
                if similarity > self.threshold:
                    results.append({
                        'question_id': hit['_id'],
                        'question': hit['_source']['text'],
                        'similarity': float(similarity)
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"Elasticsearch search error: {e}")
            return []
    
    def save_duplicate_pairs(self, duplicate_pairs: List[Dict]):
        """
        Save identified duplicate pairs to database
        
        Args:
            duplicate_pairs: List of duplicate pair information
        """
        if self.db_conn is None:
            return
        
        try:
            cursor = self.db_conn.cursor()
            
            insert_query = """
            INSERT INTO duplicate_candidates 
            (question1_id, question2_id, similarity_score, detected_at, status)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (question1_id, question2_id) 
            DO UPDATE SET similarity_score = EXCLUDED.similarity_score
            """
            
            for pair in duplicate_pairs:
                cursor.execute(
                    insert_query,
                    (
                        pair['question1_id'],
                        pair['question2_id'],
                        pair['similarity'],
                        datetime.now(),
                        'pending_review'
                    )
                )
            
            self.db_conn.commit()
            cursor.close()
            
            logger.info(f"Saved {len(duplicate_pairs)} duplicate pairs to database")
            
        except Exception as e:
            logger.error(f"Error saving duplicates: {e}")
            self.db_conn.rollback()
    
    def mark_questions_processed(self, question_ids: List[int]):
        """
        Mark questions as processed
        
        Args:
            question_ids: List of question IDs
        """
        if self.db_conn is None:
            return
        
        try:
            cursor = self.db_conn.cursor()
            
            update_query = """
            UPDATE questions
            SET processed = TRUE, processed_at = %s
            WHERE question_id = ANY(%s)
            """
            
            cursor.execute(update_query, (datetime.now(), question_ids))
            self.db_conn.commit()
            cursor.close()
            
            logger.info(f"Marked {len(question_ids)} questions as processed")
            
        except Exception as e:
            logger.error(f"Error updating questions: {e}")
            self.db_conn.rollback()
    
    def run_batch_processing(self, hours: int = 24):
        """
        Main batch processing pipeline
        
        Args:
            hours: Number of hours to look back for new questions
        """
        logger.info("="*60)
        logger.info("STARTING BATCH DUPLICATE DETECTION")
        logger.info("="*60)
        
        start_time = datetime.now()
        
        # 1. Get new questions
        logger.info(f"Step 1: Retrieving questions from last {hours} hours...")
        df_questions = self.get_new_questions(hours)
        
        if df_questions.empty:
            logger.info("No new questions to process. Exiting.")
            return
        
        # 2. Preprocess questions
        logger.info("Step 2: Preprocessing questions...")
        df_questions['cleaned_text'] = df_questions['question_text'].apply(
            lambda x: self.preprocessor.preprocess(x, level='standard')['text']
        )
        
        # 3. Find duplicates using pairwise comparison
        logger.info("Step 3: Finding duplicates...")
        questions_list = df_questions['cleaned_text'].tolist()
        duplicate_indices = self.find_duplicates_pairwise(questions_list)
        
        # 4. Map indices to question IDs
        duplicate_pairs = []
        for dup in duplicate_indices:
            duplicate_pairs.append({
                'question1_id': df_questions.iloc[dup['question1_idx']]['question_id'],
                'question2_id': df_questions.iloc[dup['question2_idx']]['question_id'],
                'similarity': dup['similarity']
            })
        
        # 5. Save results
        logger.info("Step 4: Saving duplicate pairs...")
        self.save_duplicate_pairs(duplicate_pairs)
        
        # 6. Mark questions as processed
        logger.info("Step 5: Marking questions as processed...")
        question_ids = df_questions['question_id'].tolist()
        self.mark_questions_processed(question_ids)
        
        # Summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        logger.info("="*60)
        logger.info("BATCH PROCESSING COMPLETE")
        logger.info(f"Total questions processed: {len(df_questions)}")
        logger.info(f"Duplicate pairs found: {len(duplicate_pairs)}")
        logger.info(f"Processing time: {duration:.2f} seconds")
        logger.info("="*60)
        
        # Generate report
        self.generate_report(len(df_questions), len(duplicate_pairs), duration)
    
    def generate_report(self, total_questions: int, duplicates_found: int, duration: float):
        """
        Generate batch processing report
        
        Args:
            total_questions: Number of questions processed
            duplicates_found: Number of duplicate pairs found
            duration: Processing time in seconds
        """
        report = f"""
        BATCH DUPLICATE DETECTION REPORT
        ================================
        Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        Processing Statistics:
        - Total questions processed: {total_questions}
        - Duplicate pairs found: {duplicates_found}
        - Duplicate rate: {(duplicates_found / total_questions * 100) if total_questions > 0 else 0:.2f}%
        - Processing time: {duration:.2f} seconds
        - Avg time per question: {(duration / total_questions) if total_questions > 0 else 0:.4f} seconds
        
        Next Steps:
        - {duplicates_found} pairs pending manual review
        - High-confidence pairs (>0.95) will be auto-merged
        - Medium-confidence pairs (0.85-0.95) require human review
        """
        
        # Save report
        with open(f'logs/batch_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt', 'w') as f:
            f.write(report)
        
        logger.info(report)
    
    def close(self):
        """Close database connections"""
        if self.db_conn:
            self.db_conn.close()
        if self.es_client:
            self.es_client.close()


def main():
    """Main entry point for batch processing"""
    # Parse command line arguments
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch duplicate question detection')
    parser.add_argument('--hours', type=int, default=24, help='Hours to look back')
    parser.add_argument('--threshold', type=float, default=0.85, help='Similarity threshold')
    
    args = parser.parse_args()
    
    # Run batch processing
    detector = BatchDuplicateDetector(similarity_threshold=args.threshold)
    
    try:
        detector.run_batch_processing(hours=args.hours)
    except Exception as e:
        logger.error(f"Batch processing failed: {e}", exc_info=True)
    finally:
        detector.close()


if __name__ == "__main__":
    main()
