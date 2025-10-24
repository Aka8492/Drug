# streamlit_app/utils/backend_connector.py
import sys
from pathlib import Path
import json
import pandas as pd
from datetime import datetime, timedelta
import glob

# Add project paths
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "src"))

import config
from enhanced_detector import EnhancedDrugDetector

class BackendConnector:
    """Connector class to interface with the drug detection backend."""
    
    def __init__(self):
        self.detector = None
        self._initialize_detector()
    
    def _initialize_detector(self):
        """Initialize the enhanced detector."""
        try:
            self.detector = EnhancedDrugDetector()
            return True
        except Exception as e:
            print(f"Error initializing detector: {e}")
            return False
    
    def detect_text(self, text):
        """Detect drugs in a single text message."""
        if not self.detector:
            return {
                "detected": False,
                "error": "Detector not available",
                "confidence_score": 0.0,
                "risk_level": "unknown"
            }
        
        try:
            result = self.detector.detect_comprehensive(text)
            return result
        except Exception as e:
            return {
                "detected": False,
                "error": str(e),
                "confidence_score": 0.0,
                "risk_level": "error"
            }
    
    def detect_batch(self, texts):
        """Detect drugs in multiple texts."""
        results = []
        for text in texts:
            result = self.detect_text(text)
            results.append({
                "text": text,
                "detected": result["detected"],
                "confidence": result["confidence_score"],
                "risk_level": result["risk_level"]
            })
        return results
    
    def get_system_stats(self):
        """Get system statistics and metrics."""
        try:
            # Count data files
            data_files = list(config.DATA_DIR.glob("scraped_data_*.json"))
            model_files = list(config.MODELS_DIR.glob("*.pkl"))
            
            # Load slang and emoji data
            with open(config.SLANG_FILE, 'r', encoding='utf-8') as f:
                slang_data = json.load(f)
            
            with open(config.EMOJI_FILE, 'r', encoding='utf-8') as f:
                emoji_data = json.load(f)
            
            # Calculate statistics
            total_categories = len(slang_data)
            total_terms = sum(len(terms) for terms in slang_data.values())
            
            # Analyze recent data if available
            total_messages = 0
            total_detections = 0
            recent_activity = []
            
            if data_files:
                # Get most recent file
                latest_file = max(data_files, key=lambda x: x.stat().st_mtime)
                
                try:
                    with open(latest_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    total_messages = len(data)
                    total_detections = sum(1 for msg in data 
                                         if msg.get('detections', {}).get('detected', False))
                    
                    # Generate mock recent activity for demo
                    base_date = datetime.now() - timedelta(days=7)
                    for i in range(7):
                        date = base_date + timedelta(days=i)
                        # Mock data - in real implementation, calculate from actual data
                        detections = max(0, int(total_detections/7 + (i-3)*2))
                        recent_activity.append({
                            "date": date.strftime("%Y-%m-%d"),
                            "detections": detections
                        })
                    
                except Exception as e:
                    print(f"Error reading data file: {e}")
            
            return {
                "total_messages": total_messages,
                "total_detections": total_detections,
                "detection_rate": total_detections / total_messages if total_messages > 0 else 0,
                "trained_models": len(model_files),
                "ml_available": len(model_files) > 0,
                "drug_categories": total_categories,
                "total_terms": total_terms,
                "recent_messages": min(50, total_messages),  # Mock recent count
                "recent_activity": recent_activity
            }
        
        except Exception as e:
            print(f"Error getting system stats: {e}")
            return {
                "total_messages": 0,
                "total_detections": 0,
                "detection_rate": 0,
                "trained_models": 0,
                "ml_available": False,
                "drug_categories": 0,
                "total_terms": 0,
                "recent_messages": 0,
                "recent_activity": []
            }
    
    def get_data_files(self):
        """Get list of available data files."""
        try:
            data_files = list(config.DATA_DIR.glob("scraped_data_*.json"))
            files_info = []
            
            for file_path in data_files:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    files_info.append({
                        "filename": file_path.name,
                        "path": str(file_path),
                        "size_mb": file_path.stat().st_size / (1024 * 1024),
                        "messages": len(data),
                        "detections": sum(1 for msg in data 
                                       if msg.get('detections', {}).get('detected', False)),
                        "created": datetime.fromtimestamp(file_path.stat().st_ctime)
                    })
                except Exception:
                    continue
            
            return sorted(files_info, key=lambda x: x['created'], reverse=True)
        
        except Exception as e:
            print(f"Error getting data files: {e}")
            return []
    
    def load_scraped_data(self, filename):
        """Load specific scraped data file."""
        try:
            file_path = config.DATA_DIR / filename
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"Error loading data file: {e}")
            return []
    
    def run_scraping(self, target_channel, message_limit=100):
        """Run Telegram scraping (placeholder - integrate with your scraper)."""
        # This would integrate with your telegram_scrapper.py
        # For now, return a mock response
        return {
            "success": True,
            "message": f"Scraping initiated for {target_channel} (limit: {message_limit})",
            "estimated_time": "2-5 minutes"
        }
    
    def run_training(self):
        """Run ML model training (placeholder - integrate with your trainer)."""
        # This would integrate with your train_models.py
        # For now, return a mock response
        return {
            "success": True,
            "message": "Training initiated",
            "estimated_time": "5-15 minutes"
        }
