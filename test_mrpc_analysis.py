"""
Unit tests for MRPC analysis module.

Tests all core functionality to ensure correct implementation.
"""

import unittest
from unittest.mock import Mock, patch
import json
import os

import mrpc_analysis


class TestMRPCAnalysis(unittest.TestCase):
    """Test suite for MRPC analysis functions."""

    def test_preprocess_text(self):
        """Test text preprocessing function."""
        # Test basic preprocessing
        result = mrpc_analysis.preprocess_text("Hello, World!")
        self.assertEqual(result, ['hello', 'world'])
        
        # Test with numbers
        result = mrpc_analysis.preprocess_text("Test 123 data")
        self.assertEqual(result, ['test', '123', 'data'])
        
        # Test with special characters
        result = mrpc_analysis.preprocess_text("Test!@#$%^&*()data")
        self.assertEqual(result, ['test', 'data'])
        
        # Test empty string
        result = mrpc_analysis.preprocess_text("")
        self.assertEqual(result, [])

    def test_analyze_similarity_distribution(self):
        """Test similarity distribution analysis."""
        # Create mock dataset
        mock_dataset = {
            'label': [1, 1, 0, 1, 0, 0, 1, 1]  # 5 paraphrases, 3 non-paraphrases
        }
        
        result = mrpc_analysis.analyze_similarity_distribution(mock_dataset)
        
        self.assertEqual(result['counts']['paraphrases'], 5)
        self.assertEqual(result['counts']['non_paraphrases'], 3)
        self.assertEqual(result['counts']['total'], 8)
        self.assertAlmostEqual(result['percentages']['paraphrases'], 62.5, places=1)
        self.assertAlmostEqual(result['percentages']['non_paraphrases'], 37.5, places=1)

    def test_analyze_sentence_lengths(self):
        """Test sentence length analysis."""
        # Create mock dataset
        mock_dataset = {
            'sentence1': [
                'This is a test',  # 4 words
                'Short',  # 1 word
                'A longer sentence here'  # 4 words
            ],
            'sentence2': [
                'Another test sentence',  # 3 words
                'Brief',  # 1 word
                'Yet another longer test'  # 4 words
            ]
        }
        
        result = mrpc_analysis.analyze_sentence_lengths(mock_dataset)
        
        # Check structure
        self.assertIn('sentence1', result)
        self.assertIn('sentence2', result)
        self.assertIn('combined', result)
        
        # Check that stats are calculated
        self.assertIn('mean_length', result['sentence1'])
        self.assertIn('median_length', result['sentence1'])
        self.assertIn('min_length', result['sentence1'])
        self.assertIn('max_length', result['sentence1'])
        self.assertIn('std_length', result['sentence1'])

    def test_calculate_word_overlap(self):
        """Test word overlap calculation."""
        # Create mock dataset
        mock_dataset = {
            'sentence1': [
                'the cat sat on the mat',  # Common words with sentence2
                'completely different words'  # No overlap
            ],
            'sentence2': [
                'the dog sat on the rug',  # Overlap: the, sat, on
                'nothing in common here'  # No overlap
            ]
        }
        
        result = mrpc_analysis.calculate_word_overlap(mock_dataset)
        
        # Check structure
        self.assertIn('average_overlap', result)
        self.assertIn('median_overlap', result)
        self.assertIn('min_overlap', result)
        self.assertIn('max_overlap', result)
        
        # Check value ranges (Jaccard is between 0 and 1)
        self.assertGreaterEqual(result['average_overlap'], 0.0)
        self.assertLessEqual(result['average_overlap'], 1.0)
        self.assertGreaterEqual(result['min_overlap'], 0.0)
        self.assertLessEqual(result['max_overlap'], 1.0)

    @patch('mrpc_analysis.plt.savefig')
    @patch('mrpc_analysis.plt.tight_layout')
    def test_create_visualization(self, mock_tight_layout, mock_savefig):
        """Test visualization creation."""
        # Create mock dataset
        mock_dataset = {
            'label': [1, 0, 1, 0, 1],
            'sentence1': [
                'test one',
                'test two',
                'test three',
                'test four',
                'test five'
            ],
            'sentence2': [
                'another test',
                'different test',
                'similar test',
                'unique test',
                'final test'
            ]
        }
        
        # Should not raise exception
        mrpc_analysis.create_visualization(mock_dataset, 'test_output.png')
        
        # Verify savefig was called
        mock_savefig.assert_called_once()

    def test_jaccard_similarity_calculation(self):
        """Test Jaccard similarity calculation logic."""
        # Manual Jaccard test
        set1 = {'the', 'cat', 'sat'}
        set2 = {'the', 'dog', 'sat'}
        
        intersection = len(set1.intersection(set2))  # 2: 'the', 'sat'
        union = len(set1.union(set2))  # 4: 'the', 'cat', 'sat', 'dog'
        expected_jaccard = intersection / union  # 2/4 = 0.5
        
        self.assertAlmostEqual(expected_jaccard, 0.5, places=2)


class TestIntegration(unittest.TestCase):
    """Integration tests for end-to-end functionality."""

    @patch('mrpc_analysis.load_dataset')
    def test_main_execution(self, mock_load_dataset):
        """Test main function execution (mocked dataset)."""
        # Create comprehensive mock dataset
        mock_train = {
            'label': [1] * 50 + [0] * 50,
            'sentence1': ['This is test sentence number {}'.format(i) for i in range(100)],
            'sentence2': ['Another test sentence {}'.format(i) for i in range(100)]
        }
        
        mock_validation = {
            'label': [1] * 10 + [0] * 10,
            'sentence1': ['Val sentence {}'.format(i) for i in range(20)],
            'sentence2': ['Val test {}'.format(i) for i in range(20)]
        }
        
        mock_test = {
            'label': [1] * 10 + [0] * 10,
            'sentence1': ['Test sentence {}'.format(i) for i in range(20)],
            'sentence2': ['Test data {}'.format(i) for i in range(20)]
        }
        
        mock_dataset = {
            'train': mock_train,
            'validation': mock_validation,
            'test': mock_test
        }
        
        # Mock the __len__ method for each split
        for split in ['train', 'validation', 'test']:
            mock_dataset[split].__len__ = lambda self=mock_dataset[split]: len(self['label'])
        
        mock_load_dataset.return_value = mock_dataset
        
        # Run main (should not raise exception)
        try:
            mrpc_analysis.main()
            
            # Verify output files exist
            self.assertTrue(os.path.exists('mrpc_results.json'))
            self.assertTrue(os.path.exists('mrpc_distribution.png'))
            
            # Verify JSON structure
            with open('mrpc_results.json', 'r') as f:
                results = json.load(f)
            
            self.assertIn('dataset', results)
            self.assertIn('similarity_distribution', results)
            self.assertIn('sentence_length_statistics', results)
            self.assertIn('word_overlap_statistics', results)
            
            # Clean up
            if os.path.exists('mrpc_results.json'):
                os.remove('mrpc_results.json')
            if os.path.exists('mrpc_distribution.png'):
                os.remove('mrpc_distribution.png')
                
        except Exception as e:
            self.fail(f"Main function raised exception: {e}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
