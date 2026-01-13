# Narrative Consistency Checker

A machine learning-based tool for detecting narrative inconsistencies and contradictions in text documents using NLI (Natural Language Inference) and semantic embeddings.

## Overview

This project analyzes novels and long-form texts to identify potential contradictions and logical inconsistencies within the narrative. It uses:

- **Semantic Embeddings**: `sentence-transformers/all-mpnet-base-v2` for text representation
- **Natural Language Inference**: `roberta-large-mnli` for contradiction detection
- **Pathway Framework**: For efficient document processing and chunking

## Features

- 📖 **Multi-book Support**: Process multiple novels simultaneously
- 🔍 **Chunk-based Analysis**: Intelligent text chunking with overlap for context preservation
- 🧠 **Semantic Similarity**: Uses sentence transformers for finding related passages
- ⚖️ **Contradiction Detection**: NLI-based classification for identifying logical contradictions
- 📊 **Comprehensive Evaluation**: Generates detailed reports on inconsistencies

## Project Structure

```
narrative-checker1/
├── main.py                 # Main entry point with Pathway integration
├── enhanced_solution.py    # Advanced processing pipeline
├── evaluate.py            # Evaluation and metrics computation
├── utils.py               # Utility functions
├── fix_data.py            # Data cleaning and preprocessing
├── requirements.txt       # Project dependencies
├── data/
│   ├── train.csv         # Training dataset
│   ├── test.csv          # Test dataset
│   ├── train_fixed.csv   # Cleaned training data
│   ├── test_fixed.csv    # Cleaned test data
│   └── novels/           # Input novel texts
├── output/
│   └── results.csv       # Analysis results
├── cache/                # Model cache directory
├── indexes/              # Index files for efficient lookup
└── README.md             # This file
```

## Installation

1. **Clone or setup the project**:
   ```bash
   cd narrative-checker1
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Required packages**:
   - `pathway>=0.8.0` - Stream processing framework
   - `anthropic>=0.18.0` - API client
   - `torch` & `transformers` - Deep learning models
   - `sentence-transformers` - Semantic embeddings
   - `pandas`, `numpy` - Data processing
   - `scikit-learn` - ML utilities
   - `matplotlib`, `seaborn` - Visualization

## Usage

### Basic Usage

Run the main pipeline:
```bash
python main.py
```

### Data Processing

Clean and prepare your data:
```bash
python fix_data.py
```

### Evaluation

Evaluate model performance:
```bash
python evaluate.py
```

### Custom Analysis

Import and use the enhanced solution:
```python
from enhanced_solution import NarrativeChecker

checker = NarrativeChecker()
results = checker.analyze_text("your_novel.txt")
```

## Configuration

Edit the `Config` class in `main.py` to customize:

```python
chunk_size = 350          # Chunk size in tokens
chunk_overlap = 80        # Overlap between chunks
top_k = 6                 # Top-k similar passages to retrieve
contradiction_threshold = 0.6  # Threshold for contradiction detection
embed_model = "sentence-transformers/all-mpnet-base-v2"
nli_model = "roberta-large-mnli"
```

## How It Works

1. **Text Chunking**: Documents are split into overlapping chunks to preserve context
2. **Embedding Generation**: Each chunk is converted to semantic embeddings
3. **Similarity Search**: For each chunk, similar passages are retrieved using embeddings
4. **Contradiction Detection**: NLI model classifies pairs as contradictory or consistent
5. **Result Aggregation**: Inconsistencies are compiled into a comprehensive report

## Input Data Format

The `data/` directory should contain:
- CSV files with text data (e.g., `train.csv`, `test.csv`)
- Novel text files in `data/novels/` directory

Expected CSV columns:
- `text` - The narrative text to analyze
- `label` (optional) - Ground truth labels for evaluation

## Output

Results are saved to `output/results.csv` with:
- Identified inconsistencies
- Confidence scores
- Passage pairs that contradict each other

## Dependencies

See `requirements.txt` for complete list. Key dependencies:
- **Deep Learning**: torch, transformers
- **NLP**: sentence-transformers, nltk
- **Data Processing**: pandas, numpy, scikit-learn
- **Framework**: pathway
- **Visualization**: matplotlib, seaborn

## Notes

- Models are cached locally for faster subsequent runs
- Pathway framework enables efficient streaming data processing
- The contradiction threshold can be tuned based on your precision/recall requirements

## License

[Add appropriate license information]

## Author

Animesh

## Contact

Email: [animeshtajne776@gmail.com]
GitHub: @animesh-1121
LinkedIn: Animesh Tajne

