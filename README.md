# GLUE MRPC Dataset Analysis

Comprehensive analysis of the Microsoft Research Paraphrase Corpus (MRPC) dataset from the GLUE benchmark.

## 📋 Overview

This project performs detailed analysis of the MRPC dataset, which contains pairs of sentences labeled as paraphrases or non-paraphrases. The analysis includes:

- **Paraphrase Distribution**: Ratio of paraphrases vs non-paraphrases
- **Sentence Length Statistics**: Mean, median, min, max, and standard deviation
- **Word Overlap Analysis**: Jaccard similarity metrics between sentence pairs
- **Data Visualization**: Comprehensive charts and graphs

## 🚀 Quick Start

### Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Vibecoding
```

2. Install required dependencies:
```bash
pip install datasets numpy matplotlib
```

Or install from requirements file:
```bash
pip install -r requirements.txt
```

### Running the Analysis

Execute the main script:
```bash
python mrpc_analysis.py
```

This will:
1. Download the MRPC dataset (automatic on first run)
2. Perform all analyses
3. Generate visualization (`mrpc_distribution.png`)
4. Save results to `mrpc_results.json`

## 📊 Output Files

### `mrpc_results.json`
Contains structured analysis results:
```json
{
  "dataset": "GLUE MRPC",
  "split": "train",
  "total_samples": 3668,
  "similarity_distribution": {
    "counts": {
      "paraphrases": 2753,
      "non_paraphrases": 915,
      "total": 3668
    },
    "percentages": {
      "paraphrases": 75.08,
      "non_paraphrases": 24.92
    }
  },
  "sentence_length_statistics": {...},
  "word_overlap_statistics": {...}
}
```

### `mrpc_distribution.png`
Multi-panel visualization showing:
- Paraphrase distribution (pie chart)
- Sentence length distribution (histogram)
- Word overlap distribution (histogram)
- Overlap comparison: paraphrases vs non-paraphrases (box plot)

## 🔧 Module API

### Core Functions

#### `load_glue_mrpc_dataset()`
Loads the MRPC dataset from HuggingFace.

**Returns:** Dict with train/validation/test splits

#### `preprocess_text(text: str) -> List[str]`
Preprocesses text by converting to lowercase and extracting words.

**Args:**
- `text`: Input text string

**Returns:** List of preprocessed words

#### `analyze_similarity_distribution(dataset) -> Dict`
Analyzes distribution of paraphrases vs non-paraphrases.

**Args:**
- `dataset`: MRPC dataset split

**Returns:** Dict with counts and percentages

#### `analyze_sentence_lengths(dataset) -> Dict`
Calculates length statistics for sentence pairs.

**Args:**
- `dataset`: MRPC dataset split

**Returns:** Dict with statistical measures (mean, median, min, max, std)

#### `calculate_word_overlap(dataset) -> Dict`
Computes word overlap using Jaccard similarity.

**Args:**
- `dataset`: MRPC dataset split

**Returns:** Dict with overlap statistics

#### `create_visualization(dataset, output_path: str)`
Generates comprehensive visualization of dataset.

**Args:**
- `dataset`: MRPC dataset split
- `output_path`: Path to save PNG file (default: "mrpc_distribution.png")

## 📈 Analysis Methodology

### Jaccard Similarity
Word overlap is calculated using Jaccard similarity:

```
J(A, B) = |A ∩ B| / |A ∪ B|
```

Where:
- A = set of words in sentence 1
- B = set of words in sentence 2
- Values range from 0 (no overlap) to 1 (identical)

### Text Preprocessing
- Convert to lowercase
- Extract alphanumeric words only
- Remove punctuation and special characters

## 🧪 Code Quality

This project follows best practices:

- ✅ **PEP 8 Compliant**: Code follows Python style guidelines
- ✅ **Type Hints**: All functions include type annotations
- ✅ **Comprehensive Documentation**: Module and function docstrings
- ✅ **DRY Principle**: No code duplication
- ✅ **Error Handling**: Proper exception handling

### Run Code Quality Checks

Check PEP 8 compliance:
```bash
flake8 mrpc_analysis.py --max-line-length=100
```

Run type checking:
```bash
mypy mrpc_analysis.py
```

## 📦 Dependencies

- `datasets`: HuggingFace datasets library for loading MRPC
- `numpy`: Numerical computing for statistics
- `matplotlib`: Data visualization

Full requirements in `requirements.txt`

## 🤝 Contributing

Contributions are welcome! Please ensure:
1. Code follows PEP 8 guidelines
2. All functions have type hints and docstrings
3. Tests pass for new functionality

## 📝 License

This project is part of the GLUE benchmark analysis suite.

## 👥 Authors

- vladislava-0607 (vladislava-0607@mail.ru)

## 📚 References

- [GLUE Benchmark](https://gluebenchmark.com/)
- [MRPC Dataset Paper](https://www.microsoft.com/en-us/research/publication/automatically-constructing-a-corpus-of-sentential-paraphrases/)
- [HuggingFace Datasets](https://huggingface.co/docs/datasets/)
