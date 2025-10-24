import os
import json
import re
import easyocr
from PIL import Image

# Initialize OCR reader
reader = easyocr.Reader(['en'])

# Base directory paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SLANG_PATH = os.path.join(BASE_DIR, "rules", "slang.json")
EMOJI_PATH = os.path.join(BASE_DIR, "rules", "emoji.json")

# Load drug detection rules
with open(SLANG_PATH, "r", encoding="utf-8") as f:
    slang_rules = json.load(f)

with open(EMOJI_PATH, "r", encoding="utf-8") as f:
    emoji_rules = json.load(f)

class DrugDetector:
    def __init__(self):
        self.slang_dict = self._build_slang_dictionary()
        self.emoji_dict = emoji_rules
        
    def _build_slang_dictionary(self):
        """Build a comprehensive dictionary from slang rules."""
        slang_dict = {}
        for drug_category, terms in slang_rules.items():
            for term in terms:
                # Convert to lowercase for case-insensitive matching
                slang_dict[term.lower()] = drug_category
        return slang_dict
    
    def detect_drugs(self, text):
        """Enhanced drug detection with multiple methods."""
        if not text:
            return {"detected": False, "matches": []}
            
        detections = {
            "detected": False,
            "slang_matches": [],
            "emoji_matches": [],
            "confidence_score": 0.0,
            "risk_level": "low"
        }
        
        # 1. Slang detection
        slang_matches = self._detect_slang(text)
        
        # 2. Emoji detection
        emoji_matches = self._detect_emojis(text)
        
        # 3. Pattern detection (phone numbers, locations, prices)
        pattern_matches = self._detect_patterns(text)
        
        # Compile results
        detections["slang_matches"] = slang_matches
        detections["emoji_matches"] = emoji_matches
        detections["pattern_matches"] = pattern_matches
        
        # Calculate confidence and risk
        if slang_matches or emoji_matches:
            detections["detected"] = True
            detections["confidence_score"] = self._calculate_confidence(
                slang_matches, emoji_matches, pattern_matches
            )
            detections["risk_level"] = self._assess_risk_level(detections["confidence_score"])
            
        return detections
    
    def _detect_slang(self, text):
        """Detect drug slang terms in text."""
        text_lower = text.lower()
        matches = []
        
        for term, category in self.slang_dict.items():
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(term) + r'\b'
            if re.search(pattern, text_lower):
                matches.append({
                    "term": term,
                    "category": category,
                    "type": "slang"
                })
        
        return matches
    
    def _detect_emojis(self, text):
        """Detect drug-related emojis in text."""
        matches = []
        
        for emoji, meanings in self.emoji_dict.items():
            if emoji in text:
                matches.append({
                    "emoji": emoji,
                    "meanings": meanings,
                    "type": "emoji"
                })
        
        return matches
    
    def _detect_patterns(self, text):
        """Detect suspicious patterns (prices, locations, contact info)."""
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
    
    def _calculate_confidence(self, slang_matches, emoji_matches, pattern_matches):
        """Calculate confidence score based on detections."""
        score = 0.0
        
        # Slang matches (highest weight)
        score += len(slang_matches) * 0.4
        
        # Emoji matches (medium weight)
        score += len(emoji_matches) * 0.3
        
        # Pattern matches (lower weight)
        score += len(pattern_matches) * 0.2
        
        # Normalize to 0-1 range
        return min(score, 1.0)
    
    def _assess_risk_level(self, confidence_score):
        """Assess risk level based on confidence score."""
        if confidence_score >= 0.7:
            return "high"
        elif confidence_score >= 0.4:
            return "medium"
        else:
            return "low"

# Global detector instance
detector = DrugDetector()

def detect_drugs(text):
    """Main detection function for backward compatibility."""
    return detector.detect_drugs(text)

def extract_text_from_image(image_path):
    """Run OCR on an image and return extracted text."""
    try:
        results = reader.readtext(image_path, detail=0)
        return " ".join(results)
    except Exception as e:
        print(f"OCR failed for {image_path}: {e}")
        return ""
