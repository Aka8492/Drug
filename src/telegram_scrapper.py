# src/telegram_scrapper.py
import json
import os
import asyncio
import sys
from pathlib import Path
from telethon import TelegramClient # type: ignore
from datetime import datetime
import easyocr # type: ignore

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent))
import config

# Import detector (with updated path)
from enhanced_detector import EnhancedDrugDetector

# --- Use config for Telegram credentials ---
api_id = config.TELEGRAM_CONFIG["api_id"]
api_hash = config.TELEGRAM_CONFIG["api_hash"]
phone_number = config.TELEGRAM_CONFIG["phone_number"]

# Target channel/user
target = "@linkiesucks"

# --- EasyOCR Reader ---
reader = easyocr.Reader(['en'])

async def main():
    async with TelegramClient("session_name", api_id, api_hash) as client:
        await client.start(phone=phone_number)
        data = []
        
        # Initialize enhanced detector
        detector = EnhancedDrugDetector()
        
        print(f"🔍 Scanning messages from {target}...")
        
        async for message in client.iter_messages(target, limit=100):  # Increased limit
            text_content = None
            message_data = {
                "id": message.id,
                "date": message.date.isoformat() if message.date else None,
                "text": None,
                "has_media": False,
                "detections": None,
                "processing_status": "success"
            }
            
            try:
                # Case 1: Direct text message
                if message.text:
                    text_content = message.text
                    message_data["text"] = text_content
                
                # Case 2: Message with image
                elif message.photo:
                    message_data["has_media"] = True
                    # Use temp directory from config
                    img_path = config.TEMP_DIR / f"temp_{message.id}.jpg"
                    
                    try:
                        await client.download_media(message, str(img_path))
                        ocr_result = reader.readtext(str(img_path), detail=0)
                        text_content = " ".join(ocr_result) if ocr_result else ""
                        message_data["text"] = text_content
                        
                        # Clean up temp file
                        if img_path.exists():
                            img_path.unlink()
                    except Exception as e:
                        message_data["processing_status"] = f"ocr_error: {str(e)}"
                        continue
                
                # Case 3: Message with other media (documents, videos, etc.)
                elif message.media:
                    message_data["has_media"] = True
                    message_data["text"] = message.message if message.message else ""
                    text_content = message_data["text"]
                
                # Run drug detection if we have text content
                if text_content and text_content.strip():
                    result = detector.detect_comprehensive(text_content)
                    message_data["detections"] = result
                    
                    # Only save messages with detections or for analysis
                    if result["detected"] or len(text_content) > 10:  # Save substantial messages
                        data.append(message_data)
                        
                        # Print real-time detection results
                        if result["detected"]:
                            print(f"🚨 DETECTION in message {message.id}:")
                            print(f"   Risk Level: {result['risk_level'].upper()}")
                            print(f"   Confidence: {result['confidence_score']:.2f}")
                            if result.get('rule_based', {}).get('slang_matches', []):
                                slang_terms = [m['term'] for m in result['rule_based']['slang_matches']]
                                print(f"   Slang: {slang_terms}")
                            if result.get('rule_based', {}).get('emoji_matches', []):
                                emojis = [m['emoji'] for m in result['rule_based']['emoji_matches']]
                                print(f"   Emojis: {emojis}")
                            print(f"   Text preview: {text_content[:100]}...")
                            print("-" * 50)
                
            except Exception as e:
                message_data["processing_status"] = f"error: {str(e)}"
                data.append(message_data)
        
        # Generate comprehensive report
        report = generate_analysis_report(data)
        
        # Save files to data directory using config paths
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        data_filename = config.DATA_DIR / f"scraped_data_{timestamp}.json"
        report_filename = config.DATA_DIR / f"analysis_report_{timestamp}.json"
        
        with open(data_filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        with open(report_filename, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Saved dataset as {data_filename}")
        print(f"📊 Saved analysis report as {report_filename}")
        print(f"📈 Summary: {report['summary']}")

def generate_analysis_report(data):
    """Generate comprehensive analysis report."""
    total_messages = len(data)
    detected_messages = [msg for msg in data if msg.get('detections', {}).get('detected', False)]
    
    # Risk level distribution
    risk_distribution = {"high": 0, "medium": 0, "low": 0}
    drug_categories = {}
    emoji_usage = {}
    
    for msg in detected_messages:
        detections = msg['detections']
        risk_level = detections.get('risk_level', 'low')
        risk_distribution[risk_level] += 1
        
        # Count drug categories
        rule_based = detections.get('rule_based', {})
        for match in rule_based.get('slang_matches', []):
            category = match['category']
            drug_categories[category] = drug_categories.get(category, 0) + 1
        
        # Count emoji usage
        for emoji_match in rule_based.get('emoji_matches', []):
            emoji = emoji_match['emoji']
            emoji_usage[emoji] = emoji_usage.get(emoji, 0) + 1
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "summary": {
            "total_messages_analyzed": total_messages,
            "messages_with_detections": len(detected_messages),
            "detection_rate": f"{(len(detected_messages)/total_messages*100):.1f}%" if total_messages > 0 else "0%"
        },
        "risk_distribution": risk_distribution,
        "top_drug_categories": dict(sorted(drug_categories.items(), key=lambda x: x[1], reverse=True)[:10]),
        "emoji_usage": dict(sorted(emoji_usage.items(), key=lambda x: x[1], reverse=True)[:10]),
        "high_risk_messages": [
            {
                "id": msg['id'],
                "confidence": msg['detections']['confidence_score'],
                "text_preview": msg['text'][:200] + "..." if len(msg['text']) > 200 else msg['text']
            }
            for msg in detected_messages 
            if msg['detections']['risk_level'] == 'high'
        ][:5]  # Top 5 high-risk messages
    }
    
    return report

if __name__ == "__main__":
    asyncio.run(main())
