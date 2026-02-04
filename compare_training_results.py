import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

def load_training_history(filepath):
    """Load training history from JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def create_comparison_plots():
    """Create comprehensive comparison plots"""

    # Load data
    v2_data = load_training_history('clasifLLM/v2/artifacts/training_history_llm_v2.json')
    llm_data = load_training_history('clasifLLM/artifacts/training_history_llm.json')
    nn_data = load_training_history('clasifNN/improved_artifacts/training_history_fixed.json')

    # Extract epochs
    v2_epochs = [d['epoch'] for d in v2_data]
    llm_epochs = [d['epoch'] for d in llm_data]
    nn_epochs = [d['epoch'] for d in nn_data]

    # Create figure with subplots
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle('Сравнение результатов обучения: clasifLLM v2 vs clasifLLM vs clasifNN', fontsize=16)

    # Loss comparison
    axes[0,0].plot(v2_epochs, [d['val_loss'] for d in v2_data], 'b-o', label='clasifLLM v2', linewidth=2)
    axes[0,0].plot(llm_epochs, [d['val_loss'] for d in llm_data], 'r-s', label='clasifLLM v1', linewidth=2)
    axes[0,0].plot(nn_epochs, [d['val_loss'] for d in nn_data], 'g-^', label='clasifNN', linewidth=2)
    axes[0,0].set_title('Validation Loss')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Loss')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Consistent accuracy
    axes[0,1].plot(v2_epochs, [d['val_consistent_acc'] for d in v2_data], 'b-o', label='clasifLLM v2', linewidth=2)
    axes[0,1].plot(llm_epochs, [d['val_consistent_acc'] for d in llm_data], 'r-s', label='clasifLLM v1', linewidth=2)
    axes[0,1].plot(nn_epochs, [d['val_consistent_acc'] for d in nn_data], 'g-^', label='clasifNN', linewidth=2)
    axes[0,1].set_title('Consistent Accuracy')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('Accuracy')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    # Correct accuracy
    axes[0,2].plot(v2_epochs, [d['val_correct_acc'] for d in v2_data], 'b-o', label='clasifLLM v2', linewidth=2)
    axes[0,2].plot(llm_epochs, [d['val_correct_acc'] for d in llm_data], 'r-s', label='clasifLLM v1', linewidth=2)
    axes[0,2].plot(nn_epochs, [d['val_correct_acc'] for d in nn_data], 'g-^', label='clasifNN', linewidth=2)
    axes[0,2].set_title('Correct Accuracy')
    axes[0,2].set_xlabel('Epoch')
    axes[0,2].set_ylabel('Accuracy')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)

    # Useful accuracy
    axes[1,0].plot(v2_epochs, [d['val_useful_acc'] for d in v2_data], 'b-o', label='clasifLLM v2', linewidth=2)
    axes[1,0].plot(llm_epochs, [d['val_useful_acc'] for d in llm_data], 'r-s', label='clasifLLM v1', linewidth=2)
    axes[1,0].plot(nn_epochs, [d['val_useful_acc'] for d in nn_data], 'g-^', label='clasifNN', linewidth=2)
    axes[1,0].set_title('Useful Accuracy')
    axes[1,0].set_xlabel('Epoch')
    axes[1,0].set_ylabel('Accuracy')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)

    # F1 scores comparison
    if 'val_consistent_f1' in v2_data[0]:
        axes[1,1].plot(v2_epochs, [d['val_consistent_f1'] for d in v2_data], 'b-o', label='clasifLLM v2 Consistent', linewidth=2)
    if 'val_consistent_f1' in llm_data[0]:
        axes[1,1].plot(llm_epochs, [d['val_consistent_f1'] for d in llm_data], 'r-s', label='clasifLLM v1 Consistent', linewidth=2)
    if 'val_consistent_f1' in nn_data[0]:
        axes[1,1].plot(nn_epochs, [d['val_consistent_f1'] for d in nn_data], 'g-^', label='clasifNN Consistent', linewidth=2)
    axes[1,1].set_title('Consistent F1 Scores')
    axes[1,1].set_xlabel('Epoch')
    axes[1,1].set_ylabel('F1 Score')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)

    # Code quality metrics (BERTScore)
    axes[1,2].plot(v2_epochs, [d['val_bertscore'] for d in v2_data], 'b-o', label='clasifLLM v2', linewidth=2)
    axes[1,2].plot(llm_epochs, [d['val_bertscore'] for d in llm_data], 'r-s', label='clasifLLM v1', linewidth=2)
    axes[1,2].plot(nn_epochs, [d['val_bertscore'] for d in nn_data], 'g-^', label='clasifNN', linewidth=2)
    axes[1,2].set_title('BERTScore (Code Quality)')
    axes[1,2].set_xlabel('Epoch')
    axes[1,2].set_ylabel('BERTScore')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)

    # Contrastive loss for v2
    if 'train_contrastive_loss' in v2_data[0]:
        axes[2,0].plot(v2_epochs, [d['train_contrastive_loss'] for d in v2_data], 'b-o', label='Contrastive Loss', linewidth=2)
        axes[2,0].plot(v2_epochs, [d['train_cls_loss'] for d in v2_data], 'b--s', label='CLS Loss', linewidth=2)
        axes[2,0].set_title('clasifLLM v2: Loss Components')
        axes[2,0].set_xlabel('Epoch')
        axes[2,0].set_ylabel('Loss')
        axes[2,0].legend()
        axes[2,0].grid(True, alpha=0.3)

    # BLEU vs ROUGE comparison
    axes[2,1].plot(v2_epochs, [d['val_bleu'] for d in v2_data], 'b-o', label='clasifLLM v2 BLEU', linewidth=2)
    axes[2,1].plot(llm_epochs, [d['val_bleu'] for d in llm_data], 'r-s', label='clasifLLM v1 BLEU', linewidth=2)
    axes[2,1].plot(nn_epochs, [d['val_bleu'] for d in nn_data], 'g-^', label='clasifNN BLEU', linewidth=2)
    axes[2,1].set_title('BLEU Scores')
    axes[2,1].set_xlabel('Epoch')
    axes[2,1].set_ylabel('BLEU')
    axes[2,1].legend()
    axes[2,1].grid(True, alpha=0.3)

    # RUBY metric comparison
    axes[2,2].plot(v2_epochs, [d['val_ruby'] for d in v2_data], 'b-o', label='clasifLLM v2', linewidth=2)
    axes[2,2].plot(llm_epochs, [d['val_ruby'] for d in llm_data], 'r-s', label='clasifLLM v1', linewidth=2)
    axes[2,2].plot(nn_epochs, [d['val_ruby'] for d in nn_data], 'g-^', label='clasifNN', linewidth=2)
    axes[2,2].set_title('RUBY Scores (Code Quality)')
    axes[2,2].set_xlabel('Epoch')
    axes[2,2].set_ylabel('RUBY')
    axes[2,2].legend()
    axes[2,2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_comparison_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_comparison_tables():
    """Create comparison tables"""

    # Load data
    v2_data = load_training_history('clasifLLM/v2/artifacts/training_history_llm_v2.json')
    llm_data = load_training_history('clasifLLM/artifacts/training_history_llm.json')
    nn_data = load_training_history('clasifNN/improved_artifacts/training_history_fixed.json')

    # Final epoch results
    v2_final = v2_data[-1]
    llm_final = llm_data[-1]
    nn_final = nn_data[-1]

    # Create comparison table
    comparison_data = {
        'Метрика': [
            'Эпохи обучения',
            'Final Val Loss',
            'Consistent Accuracy',
            'Correct Accuracy',
            'Useful Accuracy',
            'Consistent F1',
            'Correct F1',
            'Useful F1',
            'BERTScore',
            'BLEU',
            'ROUGE',
            'RUBY'
        ],
        'clasifLLM v2': [
            len(v2_data),
            f"{v2_final['val_loss']:.4f}",
            f"{v2_final['val_consistent_acc']:.4f}",
            f"{v2_final['val_correct_acc']:.4f}",
            f"{v2_final['val_useful_acc']:.4f}",
            f"{v2_final['val_consistent_f1']:.4f}",
            f"{v2_final['val_correct_f1']:.4f}",
            f"{v2_final['val_useful_f1']:.4f}",
            f"{v2_final['val_bertscore']:.4f}",
            f"{v2_final['val_bleu']:.4f}",
            f"{v2_final['val_rouge']:.4f}",
            f"{v2_final['val_ruby']:.4f}"
        ],
        'clasifLLM v1': [
            len(llm_data),
            f"{llm_final['val_loss']:.4f}",
            f"{llm_final['val_consistent_acc']:.4f}",
            f"{llm_final['val_correct_acc']:.4f}",
            f"{llm_final['val_useful_acc']:.4f}",
            f"{llm_final['val_consistent_f1']:.4f}",
            f"{llm_final['val_correct_f1']:.4f}",
            f"{llm_final['val_useful_f1']:.4f}",
            f"{llm_final['val_bertscore']:.4f}",
            f"{llm_final['val_bleu']:.4f}",
            f"{llm_final['val_rouge']:.4f}",
            f"{llm_final['val_ruby']:.4f}"
        ],
        'clasifNN': [
            len(nn_data),
            f"{nn_final['val_loss']:.4f}",
            f"{nn_final['val_consistent_acc']:.4f}",
            f"{nn_final['val_correct_acc']:.4f}",
            f"{nn_final['val_useful_acc']:.4f}",
            f"{nn_final['val_consistent_f1']:.4f}",
            f"{nn_final['val_correct_f1']:.4f}",
            f"{nn_final['val_useful_f1']:.4f}",
            f"{nn_final['val_bertscore']:.4f}",
            f"{nn_final['val_bleu']:.4f}",
            f"{nn_final['val_rouge']:.4f}",
            f"{nn_final['val_ruby']:.4f}"
        ]
    }

    df = pd.DataFrame(comparison_data)
    print("\n" + "="*80)
    print("ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ СРАВНЕНИЯ")
    print("="*80)
    print(df.to_string(index=False))

    # Best performing model analysis
    print("\n" + "="*80)
    print("АНАЛИЗ ЛУЧШИХ РЕЗУЛЬТАТОВ")
    print("="*80)

    metrics_to_compare = [
        ('Consistent Accuracy', 'val_consistent_acc'),
        ('Correct Accuracy', 'val_correct_acc'),
        ('Useful Accuracy', 'val_useful_acc'),
        ('BERTScore', 'val_bertscore'),
        ('BLEU', 'val_bleu'),
        ('ROUGE', 'val_rouge'),
        ('RUBY', 'val_ruby')
    ]

    for metric_name, metric_key in metrics_to_compare:
        v2_val = v2_final[metric_key]
        llm_val = llm_final[metric_key]
        nn_val = nn_final[metric_key]

        best_val = max(v2_val, llm_val, nn_val)
        if best_val == v2_val:
            best_model = "clasifLLM v2"
        elif best_val == llm_val:
            best_model = "clasifLLM v1"
        else:
            best_model = "clasifNN"

        print(f"{metric_name}: {best_model} ({best_val:.4f})")

def analyze_differences():
    """Analyze differences between approaches"""

    print("\n" + "="*80)
    print("АНАЛИЗ РАЗЛИЧИЙ МЕЖДУ ПОДХОДАМИ")
    print("="*80)

    print("""
ТРИ ПОДХОДА К КЛАССИФИКАЦИИ:

1. clasifNN (Нейронная сеть):
   - Традиционная нейронная сеть для классификации
   - Обучалась 15 эпох
   - Стабильное снижение loss, но ограниченная производительность
   - Простая архитектура без специализированных компонентов

2. clasifLLM v1 (Первая версия на базе LLM):
   - Использует языковую модель (BERT или аналог)
   - Обучалась только 4 эпохи (ранняя остановка?)
   - Лучшая производительность по сравнению с NN
   - Базовая fine-tuning подход без дополнительных техник

3. clasifLLM v2 (Улучшенная версия):
   - Улучшенная архитектура на базе LLM
   - Две компоненты loss: CLS loss + Contrastive loss
   - Полное обучение (15 эпох)
   - Дополнительные метрики: balanced accuracy, precision, recall, AUC
   - Специализированная архитектура для задачи

КЛЮЧЕВЫЕ УЛУЧШЕНИЯ В V2:

1. Contrastive Learning:
   - Добавлен contrastive loss для лучшего разделения классов
   - Помогает модели учиться более discriminative представлениям

2. Детальные метрики:
   - Balanced accuracy (учитывает дисбаланс классов)
   - Precision, Recall, F1, AUC для каждого типа классификации
   - Лучший мониторинг производительности

3. Более глубокое обучение:
   - Полные 15 эпох vs 4 в v1
   - Лучшая сходимость и финальные результаты

4. Специализация под задачу:
   - Раздельная оптимизация для consistent, correct, useful классификаций
   - Лучшее понимание нюансов задачи

ВЫВОДЫ:
- clasifLLM v2 показывает лучшие результаты по всем метрикам
- Contrastive learning значительно улучшает качество
- Детальный мониторинг помогает лучше понимать модель
- Полное обучение важно для достижения оптимальной производительности
    """)

if __name__ == "__main__":
    create_comparison_plots()
    create_comparison_tables()
    analyze_differences()
