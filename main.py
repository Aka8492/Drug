#!/usr/bin/env python3
"""
Drug Detection System - Main Application
Usage: python main.py [command] [options]
"""
import argparse
import asyncio
import sys
import json
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

# Try importing modules - handle missing ones gracefully
try:
    from enhanced_detector import EnhancedDrugDetector
except ImportError:
    print("⚠️  Enhanced detector not available, using basic detector")
    try:
        from detector import detect_drugs
        EnhancedDrugDetector = None
    except ImportError:
        print("❌ No detector available!")
        sys.exit(1)

try:
    from telegram_scrapper import main as scrape_telegram
except ImportError:
    print("⚠️  Telegram scraper not available")
    scrape_telegram = None

try:
    from train_models import train_and_evaluate
except ImportError:
    print("⚠️  ML training not available")
    train_and_evaluate = None

import config

def setup_logging():
    """Setup logging configuration."""
    import logging
    from datetime import datetime
    
    log_file = config.LOGS_DIR / f"drug_detection_{datetime.now().strftime('%Y%m%d')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def cmd_scrape(args):
    """Scrape Telegram messages."""
    if scrape_telegram is None:
        print("❌ Telegram scraper not available")
        return
    print("🔍 Starting Telegram scraping...")
    asyncio.run(scrape_telegram())

def cmd_train(args):
    """Train machine learning models."""
    if train_and_evaluate is None:
        print("❌ ML training not available - train_models.py missing")
        return
    print("🤖 Starting model training...")
    detector = train_and_evaluate()
    if detector:
        print("✅ Training completed successfully!")
    else:
        print("❌ Training failed!")

def cmd_detect(args):
    """Detect drugs in provided text."""
    if not args.text:
        print("❌ Please provide text to analyze with --text option")
        return
    
    # Use enhanced detector if available, otherwise fall back to basic
    if EnhancedDrugDetector is not None:
        try:
            detector = EnhancedDrugDetector()
            result = detector.detect_comprehensive(args.text)
        except Exception as e:
            print(f"⚠️  Enhanced detector failed: {e}")
            print("🔄 Falling back to basic detection...")
            result = {"detected": False, "error": str(e)}
    else:
        # Basic detection fallback
        try:
            from detector import detect_drugs
            basic_result = detect_drugs(args.text)
            
            # Convert basic result to enhanced format
            result = {
                "detected": len(basic_result) > 0 if isinstance(basic_result, list) else basic_result.get('detected', False),
                "confidence_score": 0.8 if len(basic_result) > 0 else 0.2,
                "risk_level": "medium" if len(basic_result) > 0 else "low",
                "detection_method": "basic_rules",
                "rule_based": {
                    "slang_matches": [{"term": term} for term in basic_result] if isinstance(basic_result, list) else [],
                    "emoji_matches": [],
                    "pattern_matches": []
                }
            }
        except Exception as e:
            print(f"❌ Detection failed: {e}")
            return
    
    print(f"\n📝 Text: {args.text}")
    print(f"🎯 Detected: {result['detected']}")
    print(f"📊 Confidence: {result['confidence_score']:.3f}")
    print(f"⚠️  Risk Level: {result['risk_level']}")
    print(f"🔧 Method: {result.get('detection_method', 'unknown')}")
    
    if result.get('rule_based', {}).get('slang_matches'):
        print(f"🗣️  Slang matches: {[m.get('term', m) for m in result['rule_based']['slang_matches']]}")
    
    if result.get('rule_based', {}).get('emoji_matches'):
        print(f"😀 Emoji matches: {[m.get('emoji', m) for m in result['rule_based']['emoji_matches']]}")

def cmd_analyze_file(args):
    """Analyze a file containing scraped data."""
    if not args.file or not Path(args.file).exists():
        print("❌ Please provide a valid file path with --file option")
        return
    
    try:
        with open(args.file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return
    
    print(f"📊 Analyzing {len(data)} messages from {args.file}")
    
    # Basic analysis without ML
    detections = 0
    high_risk = 0
    
    for message in data:
        if message.get('detections', {}).get('detected', False):
            detections += 1
            if message.get('detections', {}).get('risk_level') == 'high':
                high_risk += 1
    
    print(f"🎯 Total detections: {detections}/{len(data)} ({detections/len(data)*100:.1f}%)")
    print(f"⚠️  High risk messages: {high_risk}")

def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(
        description="Drug Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py scrape                    # Scrape Telegram messages
  python main.py train                     # Train ML models
  python main.py detect --text "sample text"  # Detect drugs in text
  python main.py analyze --file data.json     # Analyze scraped data file
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Scrape command
    scrape_parser = subparsers.add_parser('scrape', help='Scrape Telegram messages')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train ML models')
    
    # Detect command
    detect_parser = subparsers.add_parser('detect', help='Detect drugs in text')
    detect_parser.add_argument('--text', required=True, help='Text to analyze')
    
    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze scraped data file')
    analyze_parser.add_argument('--file', required=True, help='Path to scraped data JSON file')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Setup logging
    try:
        logger = setup_logging()
        logger.info(f"Starting drug detection system - Command: {args.command}")
    except Exception as e:
        print(f"⚠️  Logging setup failed: {e}")
    
    # Route to appropriate command handler
    if args.command == 'scrape':
        cmd_scrape(args)
    elif args.command == 'train':
        cmd_train(args)
    elif args.command == 'detect':
        cmd_detect(args)
    elif args.command == 'analyze':
        cmd_analyze_file(args)
    else:
        print(f"❌ Unknown command: {args.command}")
        parser.print_help()

if __name__ == "__main__":
    main()
