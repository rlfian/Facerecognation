"""Advanced face recognition optimization utilities"""

import numpy as np
from scipy.spatial.distance import cosine
from datetime import datetime, timedelta
import json


class FaceEmbeddingAnalyzer:
    """Analyze and optimize face embeddings for better recognition"""
    
    def __init__(self, embeddings_db, enrolled_users):
        self.embeddings_db = embeddings_db
        self.enrolled_users = enrolled_users
        self.quality_history = {}  # Track quality over time
    
    def analyze_user_embeddings(self, user_id):
        """Analyze consistency and quality of user embeddings"""
        if user_id not in self.embeddings_db:
            return None
        
        embeddings = np.array(self.embeddings_db[user_id])
        
        # Calculate pairwise similarities
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = 1 - cosine(embeddings[i], embeddings[j])
                similarities.append(sim)
        
        analysis = {
            'user_id': user_id,
            'num_embeddings': len(embeddings),
            'avg_internal_similarity': float(np.mean(similarities)) if similarities else 0,
            'min_internal_similarity': float(np.min(similarities)) if similarities else 0,
            'max_internal_similarity': float(np.max(similarities)) if similarities else 0,
            'consistency_score': self._calculate_consistency_score(similarities),
            'recommendations': self._get_recommendations(user_id, similarities)
        }
        
        return analysis
    
    def _calculate_consistency_score(self, similarities):
        """Calculate how consistent embeddings are (0-1)"""
        if not similarities:
            return 0
        
        # Higher consistency when similarities are high and low variance
        mean_sim = np.mean(similarities)
        std_sim = np.std(similarities)
        
        consistency = mean_sim * (1 - (std_sim / max(mean_sim, 0.1)))
        return max(0, min(consistency, 1.0))
    
    def _get_recommendations(self, user_id, similarities):
        """Generate recommendations for improving recognition"""
        recommendations = []
        num_samples = len(self.embeddings_db[user_id])
        
        if num_samples < 3:
            recommendations.append("Add more enrollment samples for better accuracy")
        
        if similarities and np.mean(similarities) < 0.7:
            recommendations.append("Enrollment images show low similarity - try re-enrolling with more consistent lighting and angles")
        
        if num_samples >= 10:
            recommendations.append("Sufficient samples collected - recognition should be accurate")
        
        return recommendations
    
    def refine_embeddings(self, user_id, noise_reduction=True):
        """Refine embeddings by removing outliers and averaging similar ones"""
        if user_id not in self.embeddings_db:
            return False
        
        embeddings = np.array(self.embeddings_db[user_id])
        
        if len(embeddings) < 2:
            return False
        
        # Calculate outlier scores
        outlier_scores = []
        for i, emb in enumerate(embeddings):
            distances = [cosine(emb, other) for j, other in enumerate(embeddings) if i != j]
            outlier_scores.append(np.mean(distances))
        
        # Identify outliers (top 10% most distant)
        threshold = np.percentile(outlier_scores, 90)
        inliers_idx = [i for i, score in enumerate(outlier_scores) if score <= threshold]
        
        if not inliers_idx:
            return False
        
        # Keep only inliers
        refined_embeddings = embeddings[inliers_idx].tolist()
        self.embeddings_db[user_id] = refined_embeddings
        
        return True
    
    def get_embeddings_diversity(self, user_id):
        """Measure how diverse the enrollment samples are"""
        if user_id not in self.embeddings_db:
            return 0
        
        embeddings = np.array(self.embeddings_db[user_id])
        
        if len(embeddings) < 2:
            return 0
        
        # Calculate average pairwise distance
        distances = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                dist = cosine(embeddings[i], embeddings[j])
                distances.append(dist)
        
        # Normalize to 0-1 (higher distance = more diverse)
        avg_distance = np.mean(distances)
        diversity = min(avg_distance / 0.5, 1.0)  # Normalize
        
        return float(diversity)


class AttendanceAnalytics:
    """Analyze attendance patterns and generate reports"""
    
    def __init__(self, attendance_log_path):
        self.attendance_log_path = attendance_log_path
    
    def get_daily_summary(self, date_str):
        """Get check-in count and average confidence for a specific day"""
        try:
            import pandas as pd
            df = pd.read_csv(self.attendance_log_path)
            df['date'] = pd.to_datetime(df['timestamp']).dt.date
            
            day_data = df[df['date'] == pd.to_datetime(date_str).date()]
            
            return {
                'date': date_str,
                'total_checkins': len(day_data),
                'unique_users': day_data['name'].nunique(),
                'avg_confidence': float(day_data['confidence'].str.rstrip('%').astype(float).mean()) if len(day_data) > 0 else 0
            }
        except:
            return None
    
    def get_user_attendance_rate(self, user_name, days=30):
        """Calculate attendance rate for a user over N days"""
        try:
            import pandas as pd
            df = pd.read_csv(self.attendance_log_path)
            
            # Filter for user
            user_data = df[df['name'] == user_name]
            
            # Get last N days
            cutoff_date = datetime.now() - timedelta(days=days)
            user_data = user_data[pd.to_datetime(user_data['timestamp']) >= cutoff_date]
            
            # Get unique days with check-ins
            user_data['date'] = pd.to_datetime(user_data['timestamp']).dt.date
            checkin_days = user_data['date'].nunique()
            
            return {
                'user': user_name,
                'total_checkins': len(user_data),
                'unique_checkin_days': checkin_days,
                'avg_confidence': float(user_data['confidence'].str.rstrip('%').astype(float).mean()) if len(user_data) > 0 else 0
            }
        except:
            return None


# Export classes for use in app.py
__all__ = ['FaceEmbeddingAnalyzer', 'AttendanceAnalytics']
