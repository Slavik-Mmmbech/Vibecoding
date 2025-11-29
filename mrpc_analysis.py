"""
GLUE MRPC Dataset Analysis Module.

This module provides comprehensive analysis of the Microsoft Research Paraphrase Corpus
(MRPC) dataset from the GLUE benchmark. It analyzes paraphrase distribution,
sentence length statistics, and word overlap metrics.

The MRPC dataset contains pairs of sentences with labels indicating whether
they are paraphrases or not.

Author: vladislava-0607
"""

import json
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from datasets import load_dataset
import matplotlib.pyplot as plt


def load_glue_mrpc_dataset() -> Dict:
    """
    Load the GLUE MRPC dataset from HuggingFace datasets.

    Returns:
        Dict containing 'train', 'validation', and 'test' splits.

    Raises:
        ConnectionError: If unable to download dataset.
        ValueError: If dataset format is invalid.

    Examples:
        >>> dataset = load_glue_mrpc_dataset()
        >>> 'train' in dataset
        True
    """
    try:
        dataset = load_dataset("glue", "mrpc")
        return dataset
    except Exception as e:
        raise ConnectionError(f"Failed to load MRPC dataset: {e}")


def preprocess_text(text: str) -> List[str]:
    """
    Preprocess text by converting to lowercase and extracting words.

    Args:
        text: Input text string to preprocess.

    Returns:
        List of preprocessed words (lowercase, alphanumeric only).

    Examples:
        >>> preprocess_text("Hello, World!")
        ['hello', 'world']
    """
    # Convert to lowercase
    text = text.lower()
    # Extract words (alphanumeric sequences)
    words = re.findall(r'\b[a-z0-9]+\b', text)
    return words


def analyze_similarity_distribution(dataset) -> Dict[str, Dict[str, float]]:
    """
    Analyze distribution of paraphrases vs non-paraphrases.

    Args:
        dataset: MRPC dataset split (e.g., train or validation).

    Returns:
        Dict with counts and percentages for paraphrases/non-paraphrases.
        Structure: {
            'counts': {'paraphrases': int, 'non_paraphrases': int, 'total': int},
            'percentages': {'paraphrases': float, 'non_paraphrases': float}
        }

    Examples:
        >>> distribution = analyze_similarity_distribution(dataset['train'])
        >>> 'counts' in distribution
        True
    """
    labels = dataset['label']
    
    # Count paraphrases (label=1) and non-paraphrases (label=0)
    paraphrases = sum(1 for label in labels if label == 1)
    non_paraphrases = sum(1 for label in labels if label == 0)
    total = len(labels)
    
    # Calculate percentages
    paraphrase_percent = (paraphrases / total) * 100 if total > 0 else 0
    non_paraphrase_percent = (non_paraphrases / total) * 100 if total > 0 else 0
    
    return {
        'counts': {
            'paraphrases': paraphrases,
            'non_paraphrases': non_paraphrases,
            'total': total
        },
        'percentages': {
            'paraphrases': round(paraphrase_percent, 2),
            'non_paraphrases': round(non_paraphrase_percent, 2)
        }
    }


def analyze_sentence_lengths(dataset) -> Dict[str, Dict[str, float]]:
    """
    Analyze length statistics for both sentences in pairs.

    Args:
        dataset: MRPC dataset split containing sentence pairs.

    Returns:
        Dict with statistics for sentence1 and sentence2:
        - mean_length
        - median_length
        - min_length
        - max_length
        - std_length

    Examples:
        >>> stats = analyze_sentence_lengths(dataset['train'])
        >>> 'sentence1' in stats
        True
    """
    # Calculate lengths for sentence1
    sentence1_lengths = [len(sent.split()) for sent in dataset['sentence1']]
    
    # Calculate lengths for sentence2
    sentence2_lengths = [len(sent.split()) for sent in dataset['sentence2']]
    
    def compute_stats(lengths: List[int]) -> Dict[str, float]:
        """Compute statistical measures for a list of lengths."""
        return {
            'mean_length': round(float(np.mean(lengths)), 2),
            'median_length': round(float(np.median(lengths)), 2),
            'min_length': int(np.min(lengths)),
            'max_length': int(np.max(lengths)),
            'std_length': round(float(np.std(lengths)), 2)
        }
    
    return {
        'sentence1': compute_stats(sentence1_lengths),
        'sentence2': compute_stats(sentence2_lengths),
        'combined': compute_stats(sentence1_lengths + sentence2_lengths)
    }


def calculate_word_overlap(dataset) -> Dict[str, float]:
    """
    Calculate word overlap statistics using Jaccard similarity.

    Jaccard similarity is calculated as: |A ∩ B| / |A ∪ B|
    where A and B are sets of words from sentence pairs.

    Args:
        dataset: MRPC dataset split containing sentence pairs.

    Returns:
        Dict with overlap statistics:
        - average_overlap
        - median_overlap
        - min_overlap
        - max_overlap

    Examples:
        >>> overlap = calculate_word_overlap(dataset['train'])
        >>> 0 <= overlap['average_overlap'] <= 1
        True
    """
    overlaps = []
    
    for sent1, sent2 in zip(dataset['sentence1'], dataset['sentence2']):
        # Preprocess both sentences
        words1 = set(preprocess_text(sent1))
        words2 = set(preprocess_text(sent2))
        
        # Calculate Jaccard similarity
        if len(words1.union(words2)) > 0:
            jaccard = len(words1.intersection(words2)) / len(words1.union(words2))
        else:
            jaccard = 0.0
        
        overlaps.append(jaccard)
    
    return {
        'average_overlap': round(float(np.mean(overlaps)), 4),
        'median_overlap': round(float(np.median(overlaps)), 4),
        'min_overlap': round(float(np.min(overlaps)), 4),
        'max_overlap': round(float(np.max(overlaps)), 4),
        'std_overlap': round(float(np.std(overlaps)), 4)
    }


def create_visualization(dataset, output_path: str = "mrpc_distribution.png") -> None:
    """
    Create comprehensive visualization of MRPC dataset distribution.

    Creates a figure with multiple subplots showing:
    1. Paraphrase vs non-paraphrase distribution
    2. Sentence length distribution
    3. Word overlap distribution

    Args:
        dataset: MRPC dataset split to visualize.
        output_path: Path to save the visualization PNG file.

    Raises:
        IOError: If unable to save the figure.

    Examples:
        >>> create_visualization(dataset['train'])
        # Creates 'mrpc_distribution.png'
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('GLUE MRPC Dataset Analysis', fontsize=16, fontweight='bold')
    
    # 1. Paraphrase distribution (pie chart)
    labels = dataset['label']
    paraphrases = sum(1 for label in labels if label == 1)
    non_paraphrases = sum(1 for label in labels if label == 0)
    
    axes[0, 0].pie(
        [paraphrases, non_paraphrases],
        labels=['Paraphrases', 'Non-paraphrases'],
        autopct='%1.1f%%',
        colors=['#2ecc71', '#e74c3c'],
        startangle=90
    )
    axes[0, 0].set_title('Paraphrase Distribution', fontweight='bold')
    
    # 2. Sentence length distribution (histogram)
    sentence_lengths = [len(sent.split()) for sent in dataset['sentence1']] + \
                       [len(sent.split()) for sent in dataset['sentence2']]
    
    axes[0, 1].hist(sentence_lengths, bins=30, color='#3498db', alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel('Sentence Length (words)', fontweight='bold')
    axes[0, 1].set_ylabel('Frequency', fontweight='bold')
    axes[0, 1].set_title('Sentence Length Distribution', fontweight='bold')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # 3. Word overlap distribution (histogram)
    overlaps = []
    for sent1, sent2 in zip(dataset['sentence1'], dataset['sentence2']):
        words1 = set(preprocess_text(sent1))
        words2 = set(preprocess_text(sent2))
        if len(words1.union(words2)) > 0:
            jaccard = len(words1.intersection(words2)) / len(words1.union(words2))
        else:
            jaccard = 0.0
        overlaps.append(jaccard)
    
    axes[1, 0].hist(overlaps, bins=20, color='#9b59b6', alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Jaccard Similarity', fontweight='bold')
    axes[1, 0].set_ylabel('Frequency', fontweight='bold')
    axes[1, 0].set_title('Word Overlap Distribution', fontweight='bold')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Overlap comparison: paraphrases vs non-paraphrases (box plot)
    paraphrase_overlaps = []
    non_paraphrase_overlaps = []
    
    for sent1, sent2, label in zip(dataset['sentence1'], dataset['sentence2'], dataset['label']):
        words1 = set(preprocess_text(sent1))
        words2 = set(preprocess_text(sent2))
        if len(words1.union(words2)) > 0:
            jaccard = len(words1.intersection(words2)) / len(words1.union(words2))
        else:
            jaccard = 0.0
        
        if label == 1:
            paraphrase_overlaps.append(jaccard)
        else:
            non_paraphrase_overlaps.append(jaccard)
    
    axes[1, 1].boxplot(
        [paraphrase_overlaps, non_paraphrase_overlaps],
        labels=['Paraphrases', 'Non-paraphrases'],
        patch_artist=True,
        boxprops=dict(facecolor='#1abc9c', alpha=0.7),
        medianprops=dict(color='red', linewidth=2)
    )
    axes[1, 1].set_ylabel('Jaccard Similarity', fontweight='bold')
    axes[1, 1].set_title('Overlap: Paraphrases vs Non-paraphrases', fontweight='bold')
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved to {output_path}")


def main() -> None:
    """
    Main execution function for MRPC dataset analysis.

    Performs the following steps:
    1. Loads MRPC dataset
    2. Analyzes similarity distribution
    3. Analyzes sentence lengths
    4. Calculates word overlap
    5. Creates visualization
    6. Saves results to JSON file

    Raises:
        Exception: If any analysis step fails.
    """
    print("=" * 60)
    print("GLUE MRPC Dataset Analysis")
    print("=" * 60)
    
    # Load dataset
    print("\n[1/5] Loading MRPC dataset...")
    dataset = load_glue_mrpc_dataset()
    print(f"✓ Dataset loaded successfully")
    print(f"  - Train samples: {len(dataset['train'])}")
    print(f"  - Validation samples: {len(dataset['validation'])}")
    print(f"  - Test samples: {len(dataset['test'])}")
    
    # Use training split for analysis
    train_data = dataset['train']
    
    # Analyze similarity distribution
    print("\n[2/5] Analyzing paraphrase distribution...")
    similarity_dist = analyze_similarity_distribution(train_data)
    print(f"✓ Distribution analysis complete")
    print(f"  - Paraphrases: {similarity_dist['counts']['paraphrases']} "
          f"({similarity_dist['percentages']['paraphrases']}%)")
    print(f"  - Non-paraphrases: {similarity_dist['counts']['non_paraphrases']} "
          f"({similarity_dist['percentages']['non_paraphrases']}%)")
    
    # Analyze sentence lengths
    print("\n[3/5] Analyzing sentence lengths...")
    length_stats = analyze_sentence_lengths(train_data)
    print(f"✓ Length analysis complete")
    print(f"  - Mean length: {length_stats['combined']['mean_length']} words")
    print(f"  - Median length: {length_stats['combined']['median_length']} words")
    print(f"  - Range: {length_stats['combined']['min_length']}-"
          f"{length_stats['combined']['max_length']} words")
    
    # Calculate word overlap
    print("\n[4/5] Calculating word overlap (Jaccard similarity)...")
    overlap_stats = calculate_word_overlap(train_data)
    print(f"✓ Overlap analysis complete")
    print(f"  - Average overlap: {overlap_stats['average_overlap']}")
    print(f"  - Median overlap: {overlap_stats['median_overlap']}")
    print(f"  - Range: {overlap_stats['min_overlap']}-{overlap_stats['max_overlap']}")
    
    # Create visualization
    print("\n[5/5] Creating visualization...")
    create_visualization(train_data)
    print(f"✓ Visualization created")
    
    # Compile results
    results = {
        "dataset": "GLUE MRPC",
        "split": "train",
        "total_samples": len(train_data),
        "similarity_distribution": similarity_dist,
        "sentence_length_statistics": length_stats,
        "word_overlap_statistics": overlap_stats
    }
    
    # Save to JSON
    output_file = "mrpc_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Results saved to {output_file}")
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
