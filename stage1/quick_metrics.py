"""Quick metrics computation on a small sample."""
import pandas as pd
import sys
sys.path.insert(0, '.')
from modern_rlhf.metrics import ModernMetricsEvaluator

# Load a small sample
df = pd.read_csv('clasifNN/datasets_for_eval/T2C-CONALA-CODEGEN-FINETUNED-SO.csv')
predictions = df['ModelAnswer'].fillna('').astype(str).tolist()[:100]
references = df['Answer'].fillna('').astype(str).tolist()[:100]

print(f'Computing metrics on {len(predictions)} samples...')

evaluator = ModernMetricsEvaluator()
results = evaluator.compute_all_metrics(predictions, references)

print(f'Ruby: {results["ruby"].score:.4f}')
print(f'CodeBLEU: {results["codebleu"].score:.4f}')
print(f'BERTScore: {results["bertscore"].score:.4f}')
print(f'ROUGE: {results["rouge"].score:.4f}')
print(f'BLEU: {results["bleu"].score:.4f}')
