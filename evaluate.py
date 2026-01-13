"""
Evaluation Script for Narrative Consistency Checker
Validates performance on training set and analyzes results
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from typing import Dict, List, Tuple

class NarrativeEvaluator:
    """Evaluates model performance and provides insights"""
    
    def __init__(self, output_dir: str = "./output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def evaluate_predictions(
        self, 
        y_true: List[int], 
        y_pred: List[int],
        story_ids: List[str] = None
    ) -> Dict:
        """Calculate comprehensive evaluation metrics"""
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Additional metrics
        tn, fp, fn, tp = cm.ravel()
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['true_positives'] = int(tp)
        
        # Specificity and sensitivity
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  TN: {tn:3d}  FP: {fp:3d}")
        print(f"  FN: {fn:3d}  TP: {tp:3d}")
        print("="*60 + "\n")
        
        return metrics
    
    def analyze_errors(
        self,
        df: pd.DataFrame,
        y_true_col: str = 'label',
        y_pred_col: str = 'prediction',
        rationale_col: str = 'rationale'
    ) -> pd.DataFrame:
        """Analyze false positives and false negatives"""
        
        # Identify errors
        df['is_error'] = df[y_true_col] != df[y_pred_col]
        df['error_type'] = df.apply(
            lambda row: 'false_positive' if row['is_error'] and row[y_pred_col] == 1
            else 'false_negative' if row['is_error'] and row[y_pred_col] == 0
            else 'correct',
            axis=1
        )
        
        errors = df[df['is_error']].copy()
        
        print("\n" + "="*60)
        print("ERROR ANALYSIS")
        print("="*60)
        print(f"Total Errors: {len(errors)}")
        print(f"False Positives: {sum(df['error_type'] == 'false_positive')}")
        print(f"False Negatives: {sum(df['error_type'] == 'false_negative')}")
        print("="*60)
        
        if len(errors) > 0:
            print("\nSample Errors:")
            for idx, row in errors.head(5).iterrows():
                print(f"\nStory ID: {row.get('story_id', 'N/A')}")
                print(f"True Label: {row[y_true_col]}")
                print(f"Predicted: {row[y_pred_col]}")
                print(f"Error Type: {row['error_type']}")
                if rationale_col in row:
                    print(f"Rationale: {row[rationale_col][:200]}...")
                print("-" * 40)
        
        return errors
    
    def plot_confusion_matrix(
        self,
        y_true: List[int],
        y_pred: List[int],
        save_path: str = None
    ):
        """Plot confusion matrix"""
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['Contradictory (0)', 'Consistent (1)'],
            yticklabels=['Contradictory (0)', 'Consistent (1)']
        )
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")
        
        plt.show()
    
    def analyze_rationale_patterns(
        self,
        df: pd.DataFrame,
        rationale_col: str = 'rationale'
    ) -> Dict:
        """Analyze patterns in rationales"""
        
        patterns = {
            'length_stats': {},
            'common_terms': {},
            'error_patterns': {}
        }
        
        # Length statistics
        df['rationale_length'] = df[rationale_col].str.len()
        patterns['length_stats'] = {
            'mean': df['rationale_length'].mean(),
            'median': df['rationale_length'].median(),
            'std': df['rationale_length'].std()
        }
        
        # Common terms in rationales
        all_text = ' '.join(df[rationale_col].astype(str))
        words = all_text.lower().split()
        from collections import Counter
        word_counts = Counter(words)
        patterns['common_terms'] = dict(word_counts.most_common(20))
        
        print("\n" + "="*60)
        print("RATIONALE ANALYSIS")
        print("="*60)
        print(f"Average length: {patterns['length_stats']['mean']:.0f} chars")
        print(f"Median length: {patterns['length_stats']['median']:.0f} chars")
        print(f"\nMost common terms:")
        for term, count in list(patterns['common_terms'].items())[:10]:
            print(f"  {term}: {count}")
        print("="*60 + "\n")
        
        return patterns
    
    def generate_report(
        self,
        df: pd.DataFrame,
        metrics: Dict,
        output_path: str = None
    ):
        """Generate comprehensive evaluation report"""
        
        report = {
            'summary': metrics,
            'error_analysis': {},
            'recommendations': []
        }
        
        # Error analysis
        errors = df[df['label'] != df['prediction']]
        report['error_analysis'] = {
            'total_errors': len(errors),
            'error_rate': len(errors) / len(df),
            'false_positive_rate': sum((df['label'] == 0) & (df['prediction'] == 1)) / len(df),
            'false_negative_rate': sum((df['label'] == 1) & (df['prediction'] == 0)) / len(df)
        }
        
        # Recommendations based on performance
        if metrics['accuracy'] < 0.75:
            report['recommendations'].append(
                "Low accuracy - Consider tuning contradiction threshold"
            )
        
        if metrics['precision'] < 0.70:
            report['recommendations'].append(
                "Low precision - Too many false positives. Increase contradiction threshold."
            )
        
        if metrics['recall'] < 0.70:
            report['recommendations'].append(
                "Low recall - Missing contradictions. Lower threshold or improve extraction."
            )
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"Report saved to: {output_path}")
        
        return report
    
    def cross_validate_threshold(
        self,
        df: pd.DataFrame,
        score_col: str = 'contradiction_score',
        label_col: str = 'label'
    ):
        """Find optimal contradiction threshold"""
        
        if score_col not in df.columns:
            print(f"Warning: {score_col} not found in dataframe")
            return None
        
        thresholds = np.arange(0.3, 0.9, 0.05)
        results = []
        
        for threshold in thresholds:
            y_pred = (df[score_col] >= threshold).astype(int)
            y_pred = 1 - y_pred  # Invert: high score = contradiction (0)
            
            acc = accuracy_score(df[label_col], y_pred)
            f1 = f1_score(df[label_col], y_pred, zero_division=0)
            
            results.append({
                'threshold': threshold,
                'accuracy': acc,
                'f1': f1
            })
        
        results_df = pd.DataFrame(results)
        
        # Find optimal threshold
        optimal_f1 = results_df.loc[results_df['f1'].idxmax()]
        optimal_acc = results_df.loc[results_df['accuracy'].idxmax()]
        
        print("\n" + "="*60)
        print("THRESHOLD OPTIMIZATION")
        print("="*60)
        print(f"Optimal for F1: {optimal_f1['threshold']:.2f} (F1: {optimal_f1['f1']:.4f})")
        print(f"Optimal for Accuracy: {optimal_acc['threshold']:.2f} (Acc: {optimal_acc['accuracy']:.4f})")
        print("="*60 + "\n")
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(results_df['threshold'], results_df['accuracy'], 
                label='Accuracy', marker='o')
        plt.plot(results_df['threshold'], results_df['f1'], 
                label='F1 Score', marker='s')
        plt.xlabel('Contradiction Threshold')
        plt.ylabel('Score')
        plt.title('Threshold vs Performance')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = os.path.join(self.output_dir, 'threshold_optimization.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Threshold plot saved to: {save_path}")
        plt.show()
        
        return results_df

def validate_on_training_set(
    predictions_path: str,
    ground_truth_path: str,
    output_dir: str = "./output"
):
    """Main validation function"""
    
    # Load data
    print("Loading predictions and ground truth...")
    pred_df = pd.read_csv(predictions_path)
    truth_df = pd.read_csv(ground_truth_path)
    
    # Merge
    df = truth_df.merge(pred_df, on='story_id', how='inner')
    
    print(f"Loaded {len(df)} examples")
    
    # Initialize evaluator
    evaluator = NarrativeEvaluator(output_dir)
    
    # Calculate metrics
    metrics = evaluator.evaluate_predictions(
        df['label'].tolist(),
        df['prediction'].tolist(),
        df['story_id'].tolist()
    )
    
    # Analyze errors
    errors = evaluator.analyze_errors(df)
    
    # Plot confusion matrix
    evaluator.plot_confusion_matrix(
        df['label'].tolist(),
        df['prediction'].tolist(),
        save_path=os.path.join(output_dir, 'confusion_matrix.png')
    )
    
    # Analyze rationales
    if 'rationale' in df.columns:
        patterns = evaluator.analyze_rationale_patterns(df)
    
    # Generate report
    report = evaluator.generate_report(
        df,
        metrics,
        output_path=os.path.join(output_dir, 'evaluation_report.json')
    )
    
    # Threshold optimization (if scores available)
    if 'contradiction_score' in df.columns:
        threshold_results = evaluator.cross_validate_threshold(df)
    
    # Save error analysis
    if len(errors) > 0:
        errors.to_csv(
            os.path.join(output_dir, 'error_analysis.csv'),
            index=False
        )
        print(f"\nError analysis saved to: {output_dir}/error_analysis.csv")
    
    return metrics, errors

def compare_two_models(
    predictions1_path: str,
    predictions2_path: str,
    ground_truth_path: str,
    model1_name: str = "Model 1",
    model2_name: str = "Model 2"
):
    """Compare two different models"""
    
    # Load data
    truth_df = pd.read_csv(ground_truth_path)
    pred1_df = pd.read_csv(predictions1_path)
    pred2_df = pd.read_csv(predictions2_path)
    
    # Merge
    df = truth_df.merge(
        pred1_df[['story_id', 'prediction']], 
        on='story_id'
    ).merge(
        pred2_df[['story_id', 'prediction']], 
        on='story_id',
        suffixes=('_m1', '_m2')
    )
    
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    # Calculate metrics for both
    acc1 = accuracy_score(df['label'], df['prediction_m1'])
    acc2 = accuracy_score(df['label'], df['prediction_m2'])
    
    f1_1 = f1_score(df['label'], df['prediction_m1'], zero_division=0)
    f1_2 = f1_score(df['label'], df['prediction_m2'], zero_division=0)
    
    print(f"\n{model1_name}:")
    print(f"  Accuracy: {acc1:.4f}")
    print(f"  F1 Score: {f1_1:.4f}")
    
    print(f"\n{model2_name}:")
    print(f"  Accuracy: {acc2:.4f}")
    print(f"  F1 Score: {f1_2:.4f}")
    
    print(f"\nDifference:")
    print(f"  Accuracy: {acc2 - acc1:+.4f}")
    print(f"  F1 Score: {f1_2 - f1_1:+.4f}")
    
    # Cases where they disagree
    disagreements = df[df['prediction_m1'] != df['prediction_m2']]
    print(f"\nDisagreements: {len(disagreements)} / {len(df)}")
    
    print("="*60 + "\n")
    
    return {
        'model1': {'accuracy': acc1, 'f1': f1_1},
        'model2': {'accuracy': acc2, 'f1': f1_2},
        'disagreements': len(disagreements)
    }

if __name__ == "__main__":
    import sys
    
    # Example usage
    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <predictions.csv> <ground_truth.csv>")
        sys.exit(1)
    
    predictions_path = sys.argv[1]
    ground_truth_path = sys.argv[2]
    
    metrics, errors = validate_on_training_set(
        predictions_path,
        ground_truth_path
    )