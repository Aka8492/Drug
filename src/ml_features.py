# src/ml_features.py
import re
import numpy as np
from collections import Counter
import string
import json
import sys
from pathlib import Path

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent))
import config

class FeatureExtractor:
    def __init__(self, slang_dict, emoji_dict):
        self.slang_dict = slang_dict
        self.emoji_dict = emoji_dict
        
    def extract_features(self, text):
        """Extract comprehensive features for ML models."""
        features = {}
        
        # 1. Basic text features
        features.update(self._get_basic_features(text))
        
        # 2. Slang-specific features
        features.update(self._get_slang_features(text))
        
        # 3. Emoji features
        features.update(self._get_emoji_features(text))
        
        # 4. Pattern features
        features.update(self._get_pattern_features(text))
        
        return features
    
    def _get_basic_features(self, text):
        """Basic text statistics."""
        return {
            'length': len(text),
            'word_count': len(text.split()),
            'char_count': len(text),
            'avg_word_length': np.mean([len(word) for word in text.split()]) if text.split() else 0,
            'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
            'digit_ratio': sum(1 for c in text if c.isdigit()) / len(text) if text else 0,
            'punctuation_ratio': sum(1 for c in text if c in string.punctuation) / len(text) if text else 0
        }
    
    def _get_slang_features(self, text):
        """Drug slang specific features."""
        text_lower = text.lower()
        features = {}
        
        # Count matches per drug category
        category_counts = {}
        total_matches = 0
        
        for term, category in self.slang_dict.items():
            if re.search(r'\b' + re.escape(term) + r'\b', text_lower):
                category_counts[category] = category_counts.get(category, 0) + 1
                total_matches += 1
        
        features['total_slang_matches'] = total_matches
        features['unique_categories'] = len(category_counts)
        
        # Most common drug categories as features
        top_categories = ['cocaine', 'heroin', 'weed', 'mdma', 'xanax', 'adderall_dexedrine']
        for category in top_categories:
            features[f'has_{category}'] = 1 if category in category_counts else 0
            features[f'count_{category}'] = category_counts.get(category, 0)
        
        return features
    
    def _get_emoji_features(self, text):
        """Emoji-based features."""
        features = {}
        emoji_count = 0
        drug_emoji_count = 0
        
        for emoji in self.emoji_dict.keys():
            count = text.count(emoji)
            emoji_count += count
            if count > 0:
                drug_emoji_count += count
        
        features['total_emojis'] = emoji_count
        features['drug_emojis'] = drug_emoji_count
        features['emoji_density'] = emoji_count / len(text) if text else 0
        
        return features
    
    def _get_pattern_features(self, text):
        """Suspicious pattern features."""
        features = {}
        
        # Price patterns
        price_patterns = [
            r'\$\d+', r'\d+\s*(?:dollars?|bucks?|USD)',
            r'\d+\s*(?:each|per|for)', r'cheap|expensive|cost|price'
        ]
        features['price_indicators'] = sum(1 for pattern in price_patterns 
                                         if re.search(pattern, text, re.IGNORECASE))
        
        # Location/meetup patterns
        location_patterns = [
            r'\b(?:meet|pickup|drop|location|address|near|behind|corner)\b',
            r'\b(?:dm|message|text|call|contact)\b',
            r'\b(?:tonight|today|tomorrow|asap|quick|fast)\b'
        ]
        features['location_indicators'] = sum(1 for pattern in location_patterns 
                                            if re.search(pattern, text, re.IGNORECASE))
        
        # Quantity patterns
        quantity_patterns = [
            r'\d+\s*(?:grams?|g|ounces?|oz|pounds?|lbs?|kg)',
            r'\b(?:bag|bags|pack|packs|pill|pills)\b',
            r'\d+\s*(?:x|times|pieces)'
        ]
        features['quantity_indicators'] = sum(1 for pattern in quantity_patterns 
                                            if re.search(pattern, text, re.IGNORECASE))
        
        return features
