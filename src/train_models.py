# src/train_models.py
import json
import numpy as np
import sys
from pathlib import Path
import glob

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
import config

# Import our custom modules
from ml_features import FeatureExtractor
from ml_models import DrugDetectionML

class EnhancedDrugDetectorTrainer:
    def __init__(self):
        # Load dictionaries
        self.slang_dict = self._load_slang_dict()
        self.emoji_dict = self._load_emoji_dict()
        
        # Initialize ML components
        self.feature_extractor = FeatureExtractor(self.slang_dict, self.emoji_dict)
        self.ml_detector = DrugDetectionML()
        self.ml_detector.feature_extractor = self.feature_extractor
        
    def _load_slang_dict(self):
        """Load and flatten slang dictionary."""
        try:
            with open(config.SLANG_FILE, "r", encoding="utf-8") as f:
                slang_rules = json.load(f)
            
            slang_dict = {}
            for drug_category, terms in slang_rules.items():
                for term in terms:
                    slang_dict[term.lower()] = drug_category
            
            return slang_dict
        except Exception as e:
            print(f"⚠️  Error loading slang dictionary: {e}")
            return {}
    
    def _load_emoji_dict(self):
        """Load emoji dictionary."""
        try:
            with open(config.EMOJI_FILE, "r", encoding="utf-8") as f:
                emoji_dict = json.load(f)
            return emoji_dict
        except Exception as e:
            print(f"⚠️  Error loading emoji dictionary: {e}")
            return {}

def train_and_evaluate():
    """Complete training and evaluation pipeline."""
    
    # Initialize trainer
    trainer = EnhancedDrugDetectorTrainer()
    
    # Find the most recent scraped data file
    data_files = list(config.DATA_DIR.glob("scraped_data_*.json"))
    
    if not data_files:
        print("❌ No scraped data files found!")
        print(f"Please run 'python main.py scrape' first to collect training data.")
        print(f"Looking for files in: {config.DATA_DIR}")
        return None
    
    # Use the most recent file
    scraped_data_file = max(data_files, key=lambda x: x.stat().st_mtime)
    
    try:
        print(f"📚 Loading training data from {scraped_data_file.name}...")
        
        with open(scraped_data_file, 'r', encoding='utf-8') as f:
            scraped_data = json.load(f)
        
        # Filter data with valid text and detections
        valid_data = [msg for msg in scraped_data 
                     if msg.get('text') and msg.get('detections')]
        
        if len(valid_data) < 10:
            print(f"⚠️  Warning: Only {len(valid_data)} valid samples found.")
            print("You need at least 10 samples with both text and detections.")
            print("Try running 'python main.py scrape' to collect more data.")
            return None
        
        # Prepare training data
        X, y = trainer.ml_detector.prepare_training_data(valid_data)
        
        print(f"📊 Training on {len(X)} samples...")
        print(f"📊 Positive samples (drug detected): {np.sum(y)} ({np.sum(y)/len(y)*100:.1f}%)")
        print(f"📊 Negative samples (no drug): {len(y) - np.sum(y)} ({(len(y) - np.sum(y))/len(y)*100:.1f}%)")
        
        if np.sum(y) == 0:
            print("❌ No positive samples found! Cannot train models.")
            print("Make sure your scraped data contains drug-related messages.")
            return None
        
        if np.sum(y) == len(y):
            print("❌ No negative samples found! Cannot train models.")
            print("Make sure your scraped data contains non-drug-related messages.")
            return None
        
        # Train models
        X_test, y_test = trainer.ml_detector.train_models(X, y)
        
        # Save models
        trainer.ml_detector.save_models()
        
        print("✅ Training completed successfully!")
        print("🚀 Your enhanced drug detection system is ready!")
        
        return trainer.ml_detector
        
    except FileNotFoundError:
        print(f"❌ Error: Could not find {scraped_data_file}")
        return None
    except json.JSONDecodeError:
        print(f"❌ Error: Invalid JSON in {scraped_data_file}")
        return None
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return None

if __name__ == "__main__":
    trained_detector = train_and_evaluate()
