"""
Utility Functions for Narrative Consistency Checker
"""

import os
import re
from typing import List, Dict, Tuple
import pandas as pd
from pathlib import Path

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

class DataLoader:
    """Handles loading and preprocessing of narrative data"""
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        self.novels_dir = os.path.join(data_dir, "novels")
    
    def load_dataset(self, split: str = "train") -> pd.DataFrame:
        """Load training or test dataset"""
        file_path = os.path.join(self.data_dir, f"{split}.csv")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset not found: {file_path}")
        
        df = pd.read_csv(file_path)
        print(f"Loaded {split} dataset: {len(df)} examples")
        
        return df
    
    def load_novel(self, story_id: str) -> str:
        """Load novel text by story ID"""
        novel_path = os.path.join(self.novels_dir, f"{story_id}.txt")
        
        if not os.path.exists(novel_path):
            raise FileNotFoundError(f"Novel not found: {novel_path}")
        
        with open(novel_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        
        return text
    
    def validate_data_structure(self) -> Dict[str, bool]:
        """Validate that all required data files exist"""
        checks = {}
        
        # Check CSV files
        for split in ['train', 'test']:
            csv_path = os.path.join(self.data_dir, f"{split}.csv")
            checks[f'{split}.csv exists'] = os.path.exists(csv_path)
        
        # Check novels directory
        checks['novels/ directory exists'] = os.path.isdir(self.novels_dir)
        
        if checks['novels/ directory exists']:
            novel_files = list(Path(self.novels_dir).glob("*.txt"))
            checks[f'novel files count'] = len(novel_files)
        
        return checks
    
    def get_statistics(self, split: str = "train") -> Dict:
        """Get dataset statistics"""
        df = self.load_dataset(split)
        
        stats = {
            'total_examples': len(df),
            'columns': list(df.columns),
        }
        
        # If labels exist (training set)
        if 'label' in df.columns:
            stats['label_distribution'] = df['label'].value_counts().to_dict()
            stats['positive_rate'] = df['label'].mean()
        
        # Backstory statistics
        if 'backstory' in df.columns:
            stats['backstory_length'] = {
                'mean': df['backstory'].str.len().mean(),
                'median': df['backstory'].str.len().median(),
                'max': df['backstory'].str.len().max()
            }
        
        return stats

# ============================================================================
# TEXT PREPROCESSING
# ============================================================================

class TextPreprocessor:
    """Preprocesses novel and backstory text"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common OCR errors if needed
        text = text.replace('â€™', "'")
        text = text.replace('â€"', "—")
        
        return text.strip()
    
    @staticmethod
    def extract_chapters(text: str) -> List[Dict]:
        """Extract chapters from novel text"""
        # Pattern for chapter headers
        chapter_pattern = r'(?:^|\n\n+)((?:CHAPTER|Chapter|PART|Part)\s+(?:\d+|[IVXLCDM]+)[^\n]*)'
        
        chapters = []
        matches = list(re.finditer(chapter_pattern, text, re.MULTILINE))
        
        for i, match in enumerate(matches):
            chapter_title = match.group(1)
            start = match.end()
            end = matches[i+1].start() if i+1 < len(matches) else len(text)
            
            chapter_text = text[start:end].strip()
            
            chapters.append({
                'title': chapter_title,
                'text': chapter_text,
                'position': start,
                'length': len(chapter_text)
            })
        
        return chapters
    
    @staticmethod
    def get_text_statistics(text: str) -> Dict:
        """Get statistics about a text"""
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        
        return {
            'char_count': len(text),
            'word_count': len(words),
            'sentence_count': len([s for s in sentences if s.strip()]),
            'avg_word_length': sum(len(w) for w in words) / len(words) if words else 0,
            'avg_sentence_length': len(words) / len(sentences) if sentences else 0
        }

# ============================================================================
# CACHING AND OPTIMIZATION
# ============================================================================

class CacheManager:
    """Manages caching of expensive operations"""
    
    def __init__(self, cache_dir: str = "./cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def get_cache_path(self, story_id: str, operation: str) -> str:
        """Get path for cached result"""
        return os.path.join(
            self.cache_dir,
            f"{story_id}_{operation}.json"
        )
    
    def cache_exists(self, story_id: str, operation: str) -> bool:
        """Check if cache exists"""
        return os.path.exists(self.get_cache_path(story_id, operation))
    
    def save_cache(self, story_id: str, operation: str, data: Dict):
        """Save data to cache"""
        import json
        cache_path = self.get_cache_path(story_id, operation)
        
        with open(cache_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_cache(self, story_id: str, operation: str) -> Dict:
        """Load data from cache"""
        import json
        cache_path = self.get_cache_path(story_id, operation)
        
        with open(cache_path, 'r') as f:
            return json.load(f)
    
    def clear_cache(self, story_id: str = None):
        """Clear cache for specific story or all"""
        if story_id:
            import glob
            pattern = os.path.join(self.cache_dir, f"{story_id}_*.json")
            for file in glob.glob(pattern):
                os.remove(file)
        else:
            import shutil
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir, exist_ok=True)

# ============================================================================
# BATCH PROCESSING
# ============================================================================

class BatchProcessor:
    """Process multiple stories in batches"""
    
    def __init__(self, pipeline, batch_size: int = 5):
        self.pipeline = pipeline
        self.batch_size = batch_size
        self.cache = CacheManager()
    
    def process_batch(
        self,
        df: pd.DataFrame,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """Process a batch of stories"""
        results = []
        
        for idx, row in df.iterrows():
            story_id = row['story_id']
            
            # Check cache
            if use_cache and self.cache.cache_exists(story_id, 'prediction'):
                print(f"Loading from cache: {story_id}")
                cached = self.cache.load_cache(story_id, 'prediction')
                results.append(cached)
                continue
            
            # Process
            try:
                print(f"\nProcessing {idx+1}/{len(df)}: {story_id}")
                
                # Load novel
                loader = DataLoader()
                novel_text = loader.load_novel(story_id)
                backstory = row['backstory']
                
                # Run pipeline
                prediction, rationale = self.pipeline.process_story(
                    story_id,
                    novel_text,
                    backstory
                )
                
                result = {
                    'story_id': story_id,
                    'prediction': prediction,
                    'rationale': rationale
                }
                
                # Cache result
                if use_cache:
                    self.cache.save_cache(story_id, 'prediction', result)
                
                results.append(result)
                
            except Exception as e:
                print(f"Error processing {story_id}: {e}")
                results.append({
                    'story_id': story_id,
                    'prediction': -1,  # Error marker
                    'rationale': f"Error: {str(e)}"
                })
        
        return pd.DataFrame(results)

# ============================================================================
# SUBMISSION HELPERS
# ============================================================================

class SubmissionHelper:
    """Helps create submission package"""
    
    @staticmethod
    def validate_results_format(results_path: str) -> Tuple[bool, List[str]]:
        """Validate results.csv format"""
        errors = []
        
        try:
            df = pd.read_csv(results_path)
            
            # Check required columns
            required_cols = ['story_id', 'prediction']
            for col in required_cols:
                if col not in df.columns:
                    errors.append(f"Missing column: {col}")
            
            # Check prediction values
            if 'prediction' in df.columns:
                invalid = df[~df['prediction'].isin([0, 1])]
                if len(invalid) > 0:
                    errors.append(
                        f"{len(invalid)} predictions are not 0 or 1"
                    )
            
            # Check for duplicates
            if 'story_id' in df.columns:
                duplicates = df['story_id'].duplicated()
                if duplicates.any():
                    errors.append(
                        f"{duplicates.sum()} duplicate story IDs found"
                    )
            
        except Exception as e:
            errors.append(f"Error reading file: {str(e)}")
        
        is_valid = len(errors) == 0
        return is_valid, errors
    
    @staticmethod
    def create_submission_zip(
        team_name: str,
        files: Dict[str, str],
        output_dir: str = "./"
    ) -> str:
        """Create submission ZIP file"""
        import zipfile
        
        zip_name = f"{team_name}_KDSH_2026.zip"
        zip_path = os.path.join(output_dir, zip_name)
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for archive_name, file_path in files.items():
                if os.path.exists(file_path):
                    zipf.write(file_path, arcname=archive_name)
                else:
                    print(f"Warning: {file_path} not found, skipping...")
        
        print(f"\n✓ Submission package created: {zip_path}")
        
        # Get size
        size_mb = os.path.getsize(zip_path) / (1024 * 1024)
        print(f"✓ Size: {size_mb:.2f} MB")
        
        return zip_path
    
    @staticmethod
    def create_submission_checklist() -> str:
        """Generate submission checklist"""
        checklist = """
╔══════════════════════════════════════════════════════════════╗
║          SUBMISSION CHECKLIST - KDSH 2026 TRACK A           ║
╚══════════════════════════════════════════════════════════════╝

📦 Required Files in ZIP:
  [ ] main.py or enhanced_solution.py (your main code)
  [ ] requirements.txt (all dependencies)
  [ ] results.csv (predictions for test set)
  [ ] report.pdf (max 10 pages + appendix)
  [ ] README.md (setup and run instructions)

📋 Results.csv Format:
  [ ] Contains 'story_id' column
  [ ] Contains 'prediction' column (0 or 1 only)
  [ ] Optional 'rationale' column
  [ ] No duplicate story IDs
  [ ] Covers all test examples

🔧 Code Requirements:
  [ ] Runs end-to-end without manual intervention
  [ ] Uses Pathway framework in at least one component
  [ ] Includes setup instructions
  [ ] Works in clean Python environment
  [ ] Properly handles errors

📊 Report Requirements:
  [ ] Overall approach description
  [ ] Long context handling strategy
  [ ] Causal reasoning methodology
  [ ] Key limitations discussed
  [ ] Failure cases analyzed
  [ ] Maximum 10 pages (excluding appendix)

✅ Testing:
  [ ] Validated on training set
  [ ] Checked results format
  [ ] Tested in clean environment
  [ ] Verified reproducibility

📦 Submission:
  [ ] ZIP named: <TEAMNAME>_KDSH_2026.zip
  [ ] Size reasonable (< 100 MB without novels)
  [ ] Submitted before deadline

═══════════════════════════════════════════════════════════════
"""
        return checklist

# ============================================================================
# DEBUGGING TOOLS
# ============================================================================

class DebugTools:
    """Tools for debugging and analysis"""
    
    @staticmethod
    def inspect_story(story_id: str, data_dir: str = "./data"):
        """Inspect a single story's data"""
        print(f"\n{'='*60}")
        print(f"INSPECTING STORY: {story_id}")
        print(f"{'='*60}\n")
        
        # Load novel
        loader = DataLoader(data_dir)
        try:
            novel_text = loader.load_novel(story_id)
            stats = TextPreprocessor.get_text_statistics(novel_text)
            
            print("NOVEL STATISTICS:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
            
            # Try to extract chapters
            chapters = TextPreprocessor.extract_chapters(novel_text)
            print(f"\nCHAPTERS FOUND: {len(chapters)}")
            
            if chapters:
                print("\nFirst 3 chapters:")
                for i, ch in enumerate(chapters[:3], 1):
                    print(f"  {i}. {ch['title']} ({ch['length']} chars)")
            
        except FileNotFoundError:
            print(f"✗ Novel file not found")
        
        # Load from dataset
        try:
            train_df = loader.load_dataset('train')
            if story_id in train_df['story_id'].values:
                row = train_df[train_df['story_id'] == story_id].iloc[0]
                print("\nDATASET INFO:")
                print(f"  Label: {row.get('label', 'N/A')}")
                print(f"  Backstory length: {len(row['backstory'])} chars")
                print(f"\nBACKSTORY PREVIEW:")
                print(f"  {row['backstory'][:300]}...")
        except:
            pass
        
        print(f"\n{'='*60}\n")
    
    @staticmethod
    def compare_predictions(
        pred1_path: str,
        pred2_path: str,
        label: str = "Predictions"
    ):
        """Compare two prediction files"""
        df1 = pd.read_csv(pred1_path)
        df2 = pd.read_csv(pred2_path)
        
        merged = df1.merge(df2, on='story_id', suffixes=('_1', '_2'))
        
        disagreements = merged[merged['prediction_1'] != merged['prediction_2']]
        
        print(f"\n{'='*60}")
        print(f"COMPARING {label}")
        print(f"{'='*60}")
        print(f"Total examples: {len(merged)}")
        print(f"Agreements: {len(merged) - len(disagreements)}")
        print(f"Disagreements: {len(disagreements)}")
        print(f"Agreement rate: {(1 - len(disagreements)/len(merged))*100:.1f}%")
        
        if len(disagreements) > 0:
            print(f"\nSample disagreements:")
            for idx, row in disagreements.head(5).iterrows():
                print(f"  {row['story_id']}: {row['prediction_1']} vs {row['prediction_2']}")
        
        print(f"{'='*60}\n")

# ============================================================================
# QUICK TEST
# ============================================================================

def quick_test(story_id: str = None):
    """Quick test on one story"""
    from main import NarrativeConsistencyPipeline, Config
    
    # Setup
    config = Config()
    pipeline = NarrativeConsistencyPipeline(config)
    loader = DataLoader()
    
    # Load test data
    test_df = loader.load_dataset('test')
    
    if story_id:
        if story_id not in test_df['story_id'].values:
            print(f"Story ID {story_id} not found in test set")
            return
        row = test_df[test_df['story_id'] == story_id].iloc[0]
    else:
        # Random story
        row = test_df.sample(1).iloc[0]
        story_id = row['story_id']
    
    print(f"\n{'='*60}")
    print(f"QUICK TEST ON: {story_id}")
    print(f"{'='*60}\n")
    
    # Load novel
    novel_text = loader.load_novel(story_id)
    backstory = row['backstory']
    
    # Process
    prediction, rationale = pipeline.process_story(
        story_id,
        novel_text,
        backstory
    )
    
    print(f"\n{'='*60}")
    print(f"RESULT:")
    print(f"  Prediction: {prediction}")
    print(f"  Rationale: {rationale}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    # Demo
    print("Narrative Consistency Checker - Utilities")
    print("="*60)
    
    # Validate data structure
    loader = DataLoader()
    checks = loader.validate_data_structure()
    
    print("\nData Structure Validation:")
    for check, status in checks.items():
        print(f"  {'✓' if status else '✗'} {check}: {status}")
    
    # Show statistics
    try:
        stats = loader.get_statistics('train')
        print("\nTraining Set Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    except:
        print("\n✗ Could not load training statistics")
    
    print("\n" + SubmissionHelper.create_submission_checklist())