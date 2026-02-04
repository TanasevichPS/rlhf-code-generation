"""
Validation Script: Compare Model Predictions Against Human Ratings

This script loads human evaluation data from evaluation_results_server and
compares it with predictions from different model versions.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
from scipy import stats
from collections import defaultdict

# Human rating scale: -2 to +2
# Model output: 0 to 1 (probability)


def load_human_evaluations(eval_dir: str) -> List[Dict[str, Any]]:
    """Load all human evaluation JSON files."""
    evaluations = []
    eval_path = Path(eval_dir)
    
    for json_file in eval_path.glob("*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                data['_filename'] = json_file.name
                evaluations.append(data)
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
    
    print(f"Loaded {len(evaluations)} human evaluations")
    return evaluations


def extract_qa_pairs_with_labels(evaluations: List[Dict]) -> List[Dict[str, Any]]:
    """Extract Q&A pairs with human labels from evaluations."""
    samples = []
    
    for eval_data in evaluations:
        questions_df = eval_data.get('questions_df', [])
        
        if len(questions_df) >= 2:
            # Left answer (index 0)
            left_qa = questions_df[0]
            samples.append({
                'question': left_qa.get('Question', ''),
                'answer': left_qa.get('Answer', ''),
                'human_consistent': eval_data.get('consistent_L', 0),
                'human_correct': eval_data.get('correct_L', 0),
                'human_useful': eval_data.get('useful_L', 0),
                'model_tag': left_qa.get('MODEL_TAG', 'unknown'),
                'evaluator': eval_data.get('name_input', 'Anonymous'),
                'side': 'L'
            })
            
            # Right answer (index 1)
            right_qa = questions_df[1]
            samples.append({
                'question': right_qa.get('Question', ''),
                'answer': right_qa.get('Answer', ''),
                'human_consistent': eval_data.get('consistent_R', 0),
                'human_correct': eval_data.get('correct_R', 0),
                'human_useful': eval_data.get('useful_R', 0),
                'model_tag': right_qa.get('MODEL_TAG', 'unknown'),
                'evaluator': eval_data.get('name_input', 'Anonymous'),
                'side': 'R'
            })
    
    print(f"Extracted {len(samples)} Q&A pairs with human labels")
    return samples


def human_rating_to_binary(rating: int) -> float:
    """Convert human rating (-2 to +2) to binary (0 or 1)."""
    # Ratings > 0 are positive, <= 0 are negative
    return 1.0 if rating > 0 else 0.0


def human_rating_to_probability(rating: int) -> float:
    """Convert human rating (-2 to +2) to probability (0 to 1)."""
    # Map -2 -> 0.0, -1 -> 0.25, 0 -> 0.5, 1 -> 0.75, 2 -> 1.0
    return (rating + 2) / 4.0


def load_model_and_predict(model_path: str, samples: List[Dict], model_type: str) -> Dict[str, List[float]]:
    """Load a model and generate predictions for samples."""
    import torch
    from tqdm import tqdm
    
    predictions = {
        'consistent': [],
        'correct': [],
        'useful': []
    }
    
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return predictions
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # Handle both checkpoint formats: wrapped dict or raw state_dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        if model_type == 'clasifLLM_v1':
            from clasifLLM.model import LLMClassifier
            model = LLMClassifier(model_name='codebert', device='cpu')
            model.load_state_dict(state_dict)
            model.eval()
            
            # Process in batches
            batch_size = 8
            for i in tqdm(range(0, len(samples), batch_size), desc="  Predicting"):
                batch = samples[i:i+batch_size]
                questions = [s['question'] for s in batch]
                answers = [s['answer'] for s in batch]
                
                with torch.no_grad():
                    outputs = model.predict(questions, answers)
                    for key in ['consistent', 'correct', 'useful']:
                        predictions[key].extend(outputs[key].cpu().tolist())
                        
        elif model_type == 'clasifLLM_v2':
            from clasifLLM.v2.model import EnhancedLLMClassifier
            model = EnhancedLLMClassifier(model_name='codebert', device='cpu')
            model.load_state_dict(state_dict)
            model.eval()
            
            batch_size = 8
            for i in tqdm(range(0, len(samples), batch_size), desc="  Predicting"):
                batch = samples[i:i+batch_size]
                questions = [s['question'] for s in batch]
                answers = [s['answer'] for s in batch]
                
                with torch.no_grad():
                    outputs = model.predict(questions, answers)
                    for key in ['consistent', 'correct', 'useful']:
                        predictions[key].extend(outputs[key].cpu().tolist())
                        
        elif model_type == 'clasifLLM_v3':
            from clasifLLM.v3.model import EnhancedLLMClassifier
            model = EnhancedLLMClassifier(model_name='codebert', device='cpu')
            model.load_state_dict(state_dict)
            model.eval()
            
            batch_size = 8
            for i in tqdm(range(0, len(samples), batch_size), desc="  Predicting"):
                batch = samples[i:i+batch_size]
                questions = [s['question'] for s in batch]
                answers = [s['answer'] for s in batch]
                
                with torch.no_grad():
                    outputs = model.predict(questions, answers)
                    for key in ['consistent', 'correct', 'useful']:
                        predictions[key].extend(outputs[key].cpu().tolist())
                        
    except Exception as e:
        print(f"Error loading/running model {model_path}: {e}")
        import traceback
        traceback.print_exc()
    
    return predictions


def calculate_metrics(human_labels: List[float], model_preds: List[float], metric_name: str) -> Dict[str, float]:
    """Calculate agreement metrics between human labels and model predictions."""
    if not human_labels or not model_preds or len(human_labels) != len(model_preds):
        return {}
    
    human_arr = np.array(human_labels)
    pred_arr = np.array(model_preds)
    
    # Binary accuracy
    human_binary = (human_arr > 0.5).astype(float)
    pred_binary = (pred_arr > 0.5).astype(float)
    accuracy = np.mean(human_binary == pred_binary)
    
    # Pearson correlation
    if len(set(human_arr)) > 1 and len(set(pred_arr)) > 1:
        pearson_r, pearson_p = stats.pearsonr(human_arr, pred_arr)
    else:
        pearson_r, pearson_p = 0.0, 1.0
    
    # Spearman correlation
    if len(set(human_arr)) > 1 and len(set(pred_arr)) > 1:
        spearman_r, spearman_p = stats.spearmanr(human_arr, pred_arr)
    else:
        spearman_r, spearman_p = 0.0, 1.0
    
    # Mean Absolute Error
    mae = np.mean(np.abs(human_arr - pred_arr))
    
    # Root Mean Square Error
    rmse = np.sqrt(np.mean((human_arr - pred_arr) ** 2))
    
    return {
        f'{metric_name}_accuracy': accuracy,
        f'{metric_name}_pearson_r': pearson_r,
        f'{metric_name}_pearson_p': pearson_p,
        f'{metric_name}_spearman_r': spearman_r,
        f'{metric_name}_spearman_p': spearman_p,
        f'{metric_name}_mae': mae,
        f'{metric_name}_rmse': rmse
    }


def analyze_by_model_tag(samples: List[Dict]) -> Dict[str, Dict]:
    """Analyze human ratings by generation model tag."""
    by_tag = defaultdict(lambda: {'consistent': [], 'correct': [], 'useful': []})
    
    for sample in samples:
        tag = sample['model_tag']
        by_tag[tag]['consistent'].append(sample['human_consistent'])
        by_tag[tag]['correct'].append(sample['human_correct'])
        by_tag[tag]['useful'].append(sample['human_useful'])
    
    results = {}
    for tag, ratings in by_tag.items():
        results[tag] = {
            'count': len(ratings['consistent']),
            'consistent_mean': np.mean(ratings['consistent']),
            'correct_mean': np.mean(ratings['correct']),
            'useful_mean': np.mean(ratings['useful']),
            'consistent_std': np.std(ratings['consistent']),
            'correct_std': np.std(ratings['correct']),
            'useful_std': np.std(ratings['useful']),
        }
    
    return results


def print_results(results: Dict[str, Any], title: str):
    """Pretty print results."""
    print(f"\n{'='*60}")
    print(f" {title}")
    print('='*60)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")


def main():
    # Paths
    eval_dir = "clasifNN/evaluation_results_server"
    
    # Model paths - only include LLM models that we can load
    models = {
        'clasifLLM_v1': ('best_model_llm.pt', 'clasifLLM_v1'),
        'clasifLLM_v2': ('best_model_llm_v2.pt', 'clasifLLM_v2'),
        'clasifLLM_v3': ('clasifLLM/v3/best_model_llm_v3.pt', 'clasifLLM_v3'),
    }
    
    # Load human evaluations
    evaluations = load_human_evaluations(eval_dir)
    samples = extract_qa_pairs_with_labels(evaluations)
    
    if not samples:
        print("No samples found!")
        return
    
    # Analyze human ratings distribution
    print("\n" + "="*60)
    print(" HUMAN RATINGS DISTRIBUTION")
    print("="*60)
    
    for metric in ['consistent', 'correct', 'useful']:
        ratings = [s[f'human_{metric}'] for s in samples]
        print(f"\n{metric.upper()}:")
        print(f"  Mean: {np.mean(ratings):.2f}")
        print(f"  Std:  {np.std(ratings):.2f}")
        print(f"  Min:  {np.min(ratings)}")
        print(f"  Max:  {np.max(ratings)}")
        
        # Distribution
        counts = {r: ratings.count(r) for r in [-2, -1, 0, 1, 2]}
        print(f"  Distribution: {counts}")
    
    # Analyze by model tag
    print("\n" + "="*60)
    print(" HUMAN RATINGS BY CODE GENERATION MODEL")
    print("="*60)
    
    by_tag = analyze_by_model_tag(samples)
    sorted_tags = sorted(by_tag.items(), key=lambda x: x[1]['useful_mean'], reverse=True)
    
    print(f"\n{'Model Tag':<45} {'N':>4} {'Cons':>7} {'Corr':>7} {'Usef':>7}")
    print("-" * 75)
    for tag, stats in sorted_tags:
        print(f"{tag:<45} {stats['count']:>4} {stats['consistent_mean']:>7.2f} "
              f"{stats['correct_mean']:>7.2f} {stats['useful_mean']:>7.2f}")
    
    # Prepare human labels as probabilities
    human_probs = {
        'consistent': [human_rating_to_probability(s['human_consistent']) for s in samples],
        'correct': [human_rating_to_probability(s['human_correct']) for s in samples],
        'useful': [human_rating_to_probability(s['human_useful']) for s in samples],
    }
    
    # Test each model
    all_results = {}
    
    for model_name, (model_path, model_type) in models.items():
        print(f"\n{'='*60}")
        print(f" EVALUATING: {model_name}")
        print("="*60)
        
        if not os.path.exists(model_path):
            print(f"  Model file not found: {model_path}")
            continue
        
        predictions = load_model_and_predict(model_path, samples, model_type)
        
        if not predictions['consistent']:
            print(f"  No predictions generated")
            continue
        
        model_results = {}
        for metric in ['consistent', 'correct', 'useful']:
            metrics = calculate_metrics(
                human_probs[metric], 
                predictions[metric], 
                metric
            )
            model_results.update(metrics)
            
            print(f"\n  {metric.upper()}:")
            print(f"    Accuracy:    {metrics[f'{metric}_accuracy']:.4f}")
            print(f"    Pearson r:   {metrics[f'{metric}_pearson_r']:.4f} (p={metrics[f'{metric}_pearson_p']:.4f})")
            print(f"    Spearman r:  {metrics[f'{metric}_spearman_r']:.4f} (p={metrics[f'{metric}_spearman_p']:.4f})")
            print(f"    MAE:         {metrics[f'{metric}_mae']:.4f}")
            print(f"    RMSE:        {metrics[f'{metric}_rmse']:.4f}")
        
        # Overall average
        avg_accuracy = np.mean([model_results[f'{m}_accuracy'] for m in ['consistent', 'correct', 'useful']])
        avg_pearson = np.mean([model_results[f'{m}_pearson_r'] for m in ['consistent', 'correct', 'useful']])
        avg_spearman = np.mean([model_results[f'{m}_spearman_r'] for m in ['consistent', 'correct', 'useful']])
        
        print(f"\n  OVERALL AVERAGES:")
        print(f"    Avg Accuracy:   {avg_accuracy:.4f}")
        print(f"    Avg Pearson r:  {avg_pearson:.4f}")
        print(f"    Avg Spearman r: {avg_spearman:.4f}")
        
        all_results[model_name] = {
            'avg_accuracy': avg_accuracy,
            'avg_pearson': avg_pearson,
            'avg_spearman': avg_spearman,
            **model_results
        }
    
    # Summary comparison
    if all_results:
        print("\n" + "="*60)
        print(" SUMMARY COMPARISON")
        print("="*60)
        print(f"\n{'Model':<20} {'Accuracy':>10} {'Pearson':>10} {'Spearman':>10}")
        print("-" * 55)
        for model_name, results in sorted(all_results.items(), key=lambda x: x[1]['avg_accuracy'], reverse=True):
            print(f"{model_name:<20} {results['avg_accuracy']:>10.4f} "
                  f"{results['avg_pearson']:>10.4f} {results['avg_spearman']:>10.4f}")
    
    # Save results
    output_path = "human_validation_results.json"
    with open(output_path, 'w') as f:
        json.dump({
            'samples_count': len(samples),
            'evaluators': list(set(s['evaluator'] for s in samples)),
            'model_results': all_results,
            'by_generation_model': by_tag
        }, f, indent=2, default=float)
    
    print(f"\n\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()

