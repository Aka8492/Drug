# src/json_to_csv_converter.py
import json
import pandas as pd
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
import config

class JSONToCSVConverter:
    """Convert drug detection JSON files to CSV format."""
    
    def __init__(self):
        self.output_dir = config.DATA_DIR / "csv_exports"
        self.output_dir.mkdir(exist_ok=True)
    
    def convert_scraped_data(self, json_file_path):
        """Convert scraped_data.json to CSV format."""
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Main messages table
            messages_records = []
            
            # Detailed detections table
            detections_records = []
            
            # Slang matches table
            slang_records = []
            
            # Emoji matches table
            emoji_records = []
            
            for item in data:
                message_id = item.get('id')
                
                # Main message record
                detections = item.get('detections', {})
                rule_based = detections.get('rule_based', {})
                
                messages_records.append({
                    'message_id': message_id,
                    'date': item.get('date'),
                    'text': item.get('text'),
                    'text_length': len(item.get('text', '')),
                    'has_media': item.get('has_media', False),
                    'processing_status': item.get('processing_status', 'unknown'),
                    'detected': detections.get('detected', False),
                    'confidence_score': detections.get('confidence_score', 0.0),
                    'risk_level': detections.get('risk_level', 'unknown'),
                    'detection_method': detections.get('detection_method', 'none'),
                    'total_slang_matches': len(rule_based.get('slang_matches', [])),
                    'total_emoji_matches': len(rule_based.get('emoji_matches', [])),
                    'total_pattern_matches': len(rule_based.get('pattern_matches', []))
                })
                
                # Detailed detection record
                if detections:
                    detections_records.append({
                        'message_id': message_id,
                        'detected': detections.get('detected', False),
                        'confidence_score': detections.get('confidence_score', 0.0),
                        'risk_level': detections.get('risk_level', 'unknown'),
                        'detection_method': detections.get('detection_method', 'none'),
                        'ml_probability': detections.get('ml_prediction', {}).get('probability') if detections.get('ml_prediction') else None,
                        'ml_confidence': detections.get('ml_prediction', {}).get('confidence') if detections.get('ml_prediction') else None
                    })
                
                # Slang matches records
                for match in rule_based.get('slang_matches', []):
                    slang_records.append({
                        'message_id': message_id,
                        'slang_term': match.get('term'),
                        'drug_category': match.get('category'),
                        'match_type': match.get('type', 'slang')
                    })
                
                # Emoji matches records
                for match in rule_based.get('emoji_matches', []):
                    for meaning in match.get('meanings', []):
                        emoji_records.append({
                            'message_id': message_id,
                            'emoji': match.get('emoji'),
                            'meaning': meaning,
                            'match_type': match.get('type', 'emoji')
                        })
            
            # Create DataFrames
            df_messages = pd.DataFrame(messages_records)
            df_detections = pd.DataFrame(detections_records)
            df_slang = pd.DataFrame(slang_records)
            df_emojis = pd.DataFrame(emoji_records)
            
            # Generate timestamp for filenames
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = Path(json_file_path).stem
            
            # Save CSV files
            csv_files = {}
            
            if not df_messages.empty:
                messages_path = self.output_dir / f"{base_name}_messages_{timestamp}.csv"
                df_messages.to_csv(messages_path, index=False, encoding='utf-8')
                csv_files['messages'] = messages_path
            
            if not df_detections.empty:
                detections_path = self.output_dir / f"{base_name}_detections_{timestamp}.csv"
                df_detections.to_csv(detections_path, index=False, encoding='utf-8')
                csv_files['detections'] = detections_path
            
            if not df_slang.empty:
                slang_path = self.output_dir / f"{base_name}_slang_matches_{timestamp}.csv"
                df_slang.to_csv(slang_path, index=False, encoding='utf-8')
                csv_files['slang'] = slang_path
            
            if not df_emojis.empty:
                emojis_path = self.output_dir / f"{base_name}_emoji_matches_{timestamp}.csv"
                df_emojis.to_csv(emojis_path, index=False, encoding='utf-8')
                csv_files['emojis'] = emojis_path
            
            return csv_files, {
                'total_messages': len(messages_records),
                'detected_messages': sum(1 for r in messages_records if r['detected']),
                'total_slang_matches': len(slang_records),
                'total_emoji_matches': len(emoji_records)
            }
        
        except Exception as e:
            print(f"Error converting scraped data: {e}")
            return {}, {}
    
    def convert_analysis_report(self, json_file_path):
        """Convert analysis_report.json to CSV format."""
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Summary table
            summary_records = []
            if 'summary' in data:
                for key, value in data['summary'].items():
                    summary_records.append({
                        'metric': key,
                        'value': value,
                        'category': 'summary'
                    })
            
            # Risk distribution table
            risk_records = []
            if 'risk_distribution' in data:
                for risk_level, count in data['risk_distribution'].items():
                    risk_records.append({
                        'risk_level': risk_level,
                        'count': count,
                        'category': 'risk_distribution'
                    })
            
            # Drug categories table
            categories_records = []
            if 'top_drug_categories' in data:
                for category, count in data['top_drug_categories'].items():
                    categories_records.append({
                        'drug_category': category,
                        'count': count,
                        'category': 'drug_categories'
                    })
            
            # Emoji usage table
            emoji_usage_records = []
            if 'emoji_usage' in data:
                for emoji, count in data['emoji_usage'].items():
                    emoji_usage_records.append({
                        'emoji': emoji,
                        'count': count,
                        'category': 'emoji_usage'
                    })
            
            # High-risk messages table
            high_risk_records = []
            if 'high_risk_messages' in data:
                for msg in data['high_risk_messages']:
                    high_risk_records.append({
                        'message_id': msg.get('id'),
                        'confidence': msg.get('confidence'),
                        'text_preview': msg.get('text_preview'),
                        'category': 'high_risk_messages'
                    })
            
            # Create DataFrames
            dfs = {}
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = Path(json_file_path).stem
            csv_files = {}
            
            if summary_records:
                df_summary = pd.DataFrame(summary_records)
                summary_path = self.output_dir / f"{base_name}_summary_{timestamp}.csv"
                df_summary.to_csv(summary_path, index=False, encoding='utf-8')
                csv_files['summary'] = summary_path
            
            if risk_records:
                df_risk = pd.DataFrame(risk_records)
                risk_path = self.output_dir / f"{base_name}_risk_distribution_{timestamp}.csv"
                df_risk.to_csv(risk_path, index=False, encoding='utf-8')
                csv_files['risk'] = risk_path
            
            if categories_records:
                df_categories = pd.DataFrame(categories_records)
                categories_path = self.output_dir / f"{base_name}_drug_categories_{timestamp}.csv"
                df_categories.to_csv(categories_path, index=False, encoding='utf-8')
                csv_files['categories'] = categories_path
            
            if emoji_usage_records:
                df_emojis = pd.DataFrame(emoji_usage_records)
                emojis_path = self.output_dir / f"{base_name}_emoji_usage_{timestamp}.csv"
                df_emojis.to_csv(emojis_path, index=False, encoding='utf-8')
                csv_files['emoji_usage'] = emojis_path
            
            if high_risk_records:
                df_high_risk = pd.DataFrame(high_risk_records)
                high_risk_path = self.output_dir / f"{base_name}_high_risk_{timestamp}.csv"
                df_high_risk.to_csv(high_risk_path, index=False, encoding='utf-8')
                csv_files['high_risk'] = high_risk_path
            
            return csv_files, {
                'summary_metrics': len(summary_records),
                'risk_levels': len(risk_records),
                'drug_categories': len(categories_records),
                'emoji_types': len(emoji_usage_records),
                'high_risk_messages': len(high_risk_records)
            }
        
        except Exception as e:
            print(f"Error converting analysis report: {e}")
            return {}, {}
    
    def convert_all_files(self):
        """Convert all JSON files in the data directory."""
        results = {
            'scraped_data_files': [],
            'analysis_report_files': [],
            'errors': []
        }
        
        try:
            # Find all JSON files
            scraped_files = list(config.DATA_DIR.glob("scraped_data_*.json"))
            report_files = list(config.DATA_DIR.glob("analysis_report_*.json"))
            
            print(f"Found {len(scraped_files)} scraped data files and {len(report_files)} analysis report files")
            
            # Convert scraped data files
            for file_path in scraped_files:
                try:
                    csv_files, stats = self.convert_scraped_data(file_path)
                    results['scraped_data_files'].append({
                        'source_file': file_path.name,
                        'csv_files': csv_files,
                        'stats': stats
                    })
                    print(f"✅ Converted {file_path.name}")
                except Exception as e:
                    results['errors'].append(f"Error converting {file_path.name}: {e}")
            
            # Convert analysis report files
            for file_path in report_files:
                try:
                    csv_files, stats = self.convert_analysis_report(file_path)
                    results['analysis_report_files'].append({
                        'source_file': file_path.name,
                        'csv_files': csv_files,
                        'stats': stats
                    })
                    print(f"✅ Converted {file_path.name}")
                except Exception as e:
                    results['errors'].append(f"Error converting {file_path.name}: {e}")
            
            return results
        
        except Exception as e:
            results['errors'].append(f"General conversion error: {e}")
            return results

def main():
    """Main conversion function."""
    converter = JSONToCSVConverter()
    
    # Convert all files
    results = converter.convert_all_files()
    
    # Print summary
    print("\n" + "="*50)
    print("JSON TO CSV CONVERSION SUMMARY")
    print("="*50)
    
    print(f"\n📊 Scraped Data Files Converted: {len(results['scraped_data_files'])}")
    for item in results['scraped_data_files']:
        print(f"  ✅ {item['source_file']} -> {len(item['csv_files'])} CSV files")
        print(f"     Stats: {item['stats']}")
    
    print(f"\n📈 Analysis Report Files Converted: {len(results['analysis_report_files'])}")
    for item in results['analysis_report_files']:
        print(f"  ✅ {item['source_file']} -> {len(item['csv_files'])} CSV files")
        print(f"     Stats: {item['stats']}")
    
    if results['errors']:
        print(f"\n❌ Errors ({len(results['errors'])}):")
        for error in results['errors']:
            print(f"  - {error}")
    
    print(f"\n💾 CSV files saved to: {converter.output_dir}")

if __name__ == "__main__":
    main()
