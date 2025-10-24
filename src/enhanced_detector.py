# src/enhanced_detector.py
import os
import json
import re
import numpy as np
import sys
from pathlib import Path
import easyocr

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent))
import config

class EnhancedDrugDetector:
    def __init__(self):
        # Load existing rule-based data
        self.slang_dict = self._load_slang_dict()
        self.emoji_dict = self._load_emoji_dict()
        
        # OCR reader
        self.reader = easyocr.Reader(['en'])
        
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
    
    def detect_comprehensive(self, text):
        """Comprehensive detection using rules (basic version for now)."""
        if not text or not text.strip():
            return self._empty_result()
        
        # Rule-based detection
        rule_results = self._rule_based_detection(text)
        
        # Calculate confidence
        confidence = self._calculate_rule_confidence(rule_results)
        
        # Determine if detected
        detected = (len(rule_results["slang_matches"]) > 0 or 
                   len(rule_results["emoji_matches"]) > 0)
        
        result = {
            "detected": detected,
            "confidence_score": confidence,
            "risk_level": self._assess_risk_level(confidence),
            "rule_based": rule_results,
            "ml_prediction": None,
            "features": {},
            "detection_method": "rules_only"
        }
        
        return result
    
    def _rule_based_detection(self, text):
        """Rule-based detection logic."""
        text_lower = text.lower()
        
        # Slang detection
        slang_matches = []
        for term, category in self.slang_dict.items():
            pattern = r'\b' + re.escape(term) + r'\b'
            if re.search(pattern, text_lower):
                slang_matches.append({
                    "term": term,
                    "category": category,
                    "type": "slang"
                })
        
        # Emoji detection
        emoji_matches = []
        for emoji, meanings in self.emoji_dict.items():
            if emoji in text:
                emoji_matches.append({
                    "emoji": emoji,
                    "meanings": meanings,
                    "type": "emoji"
                })
        
        # Pattern detection
        pattern_matches = self._detect_patterns(text)
        
        return {
            "slang_matches": slang_matches,
            "emoji_matches": emoji_matches,
            "pattern_matches": pattern_matches
        }
    
    def _detect_patterns(self, text):
        """Detect suspicious patterns."""
        patterns = []
        
        # Price patterns
        price_pattern = r'\$\d+|\d+\s*(?:dollars?|bucks?|USD)'
        if re.search(price_pattern, text, re.IGNORECASE):
            patterns.append({"type": "price", "pattern": "monetary_reference"})
        
        # Location/meetup patterns
        location_words = ['meet', 'pickup', 'drop', 'location', 'address', 'near']
        for word in location_words:
            if re.search(r'\b' + word + r'\b', text, re.IGNORECASE):
                patterns.append({"type": "location", "pattern": f"meetup_reference_{word}"})
                break
        
        # Quantity patterns
        quantity_pattern = r'\d+\s*(?:grams?|g|ounces?|oz|pounds?|lbs?|kg)'
        if re.search(quantity_pattern, text, re.IGNORECASE):
            patterns.append({"type": "quantity", "pattern": "weight_measurement"})
        
        return patterns
    
    def _calculate_rule_confidence(self, rule_results):
        """Calculate confidence from rule-based matches."""
        score = 0.0
        score += len(rule_results["slang_matches"]) * 0.4
        score += len(rule_results["emoji_matches"]) * 0.3
        score += len(rule_results["pattern_matches"]) * 0.2
        return min(score, 1.0)
    
    def _assess_risk_level(self, confidence_score):
        """Assess risk level based on confidence score."""
        if confidence_score >= 0.7:
            return "high"
        elif confidence_score >= 0.4:
            return "medium"
        else:
            return "low"
    
    def _empty_result(self):
        """Return empty detection result."""
        return {
            "detected": False,
            "confidence_score": 0.0,
            "risk_level": "low",
            "rule_based": {"slang_matches": [], "emoji_matches": [], "pattern_matches": []},
            "ml_prediction": None,
            "features": {},
            "detection_method": "none"
        }

# For backward compatibility with your existing detector.py
def detect_drugs(text):
    """Main detection function for backward compatibility."""
    detector = EnhancedDrugDetector()
    result = detector.detect_comprehensive(text)
    
    # Return format similar to your original detector
    if result["detected"]:
        matches = []
        for match in result["rule_based"]["slang_matches"]:
            matches.append(match["term"])
        return matches
    else:
        return []
