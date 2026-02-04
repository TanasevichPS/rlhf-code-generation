import json
import matplotlib.pyplot as plt
import numpy as np

def load_data():
    """Load training data"""
    v2_data = json.load(open('clasifLLM/v2/artifacts/training_history_llm_v2.json'))
    v1_data = json.load(open('clasifLLM/artifacts/training_history_llm.json'))
    v3_data = json.load(open('clasifLLM/v3/artifacts/training_history_llm_v3.json'))
    nn_data = json.load(open('clasifNN/improved_artifacts/training_history_fixed.json'))
    return v2_data, v1_data, v3_data, nn_data

def create_individual_plots():
    """Create individual plots for each model showing metrics over epochs"""

    v2_data, v1_data, v3_data, nn_data = load_data()

    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    # clasifLLM v2 plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('clasifLLM v2 - Эволюция метрик по эпохам (15 эпох)', fontsize=16, fontweight='bold')

    epochs_v2 = [d['epoch'] for d in v2_data]

    # Loss plots
    axes[0,0].plot(epochs_v2, [d['val_loss'] for d in v2_data], 'b-', linewidth=2, label='Val Loss')
    axes[0,0].plot(epochs_v2, [d['train_loss'] for d in v2_data], 'b--', linewidth=2, label='Train Loss')
    axes[0,0].set_title('Loss Curves', fontweight='bold')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Loss')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Component losses
    axes[0,1].plot(epochs_v2, [d['train_cls_loss'] for d in v2_data], 'r-', linewidth=2, label='CLS Loss')
    axes[0,1].plot(epochs_v2, [d['train_contrastive_loss'] for d in v2_data], 'g-', linewidth=2, label='Contrastive Loss')
    axes[0,1].set_title('Loss Components', fontweight='bold')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('Loss')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    # Accuracy plots
    axes[0,2].plot(epochs_v2, [d['val_consistent_acc'] for d in v2_data], 'purple', linewidth=2, label='Consistent')
    axes[0,2].plot(epochs_v2, [d['val_correct_acc'] for d in v2_data], 'orange', linewidth=2, label='Correct')
    axes[0,2].plot(epochs_v2, [d['val_useful_acc'] for d in v2_data], 'green', linewidth=2, label='Useful')
    axes[0,2].set_title('Accuracy Metrics', fontweight='bold')
    axes[0,2].set_xlabel('Epoch')
    axes[0,2].set_ylabel('Accuracy')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)

    # F1 scores
    axes[1,0].plot(epochs_v2, [d['val_consistent_f1'] for d in v2_data], 'purple', linewidth=2, label='Consistent F1')
    axes[1,0].plot(epochs_v2, [d['val_correct_f1'] for d in v2_data], 'orange', linewidth=2, label='Correct F1')
    axes[1,0].plot(epochs_v2, [d['val_useful_f1'] for d in v2_data], 'green', linewidth=2, label='Useful F1')
    axes[1,0].set_title('F1 Scores', fontweight='bold')
    axes[1,0].set_xlabel('Epoch')
    axes[1,0].set_ylabel('F1 Score')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)

    # Code quality metrics
    axes[1,1].plot(epochs_v2, [d['val_bertscore'] for d in v2_data], 'blue', linewidth=2, label='BERTScore')
    axes[1,1].plot(epochs_v2, [d['val_bleu'] for d in v2_data], 'red', linewidth=2, label='BLEU')
    axes[1,1].set_title('Code Quality Metrics', fontweight='bold')
    axes[1,1].set_xlabel('Epoch')
    axes[1,1].set_ylabel('Score')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)

    # Balanced accuracy
    axes[1,2].plot(epochs_v2, [d['val_consistent_balanced_accuracy'] for d in v2_data], 'purple', linewidth=2, label='Consistent Balanced')
    axes[1,2].plot(epochs_v2, [d['val_correct_balanced_accuracy'] for d in v2_data], 'orange', linewidth=2, label='Correct Balanced')
    axes[1,2].plot(epochs_v2, [d['val_useful_balanced_accuracy'] for d in v2_data], 'green', linewidth=2, label='Useful Balanced')
    axes[1,2].set_title('Balanced Accuracy', fontweight='bold')
    axes[1,2].set_xlabel('Epoch')
    axes[1,2].set_ylabel('Balanced Accuracy')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('clasifLLM_v2_epoch_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

    # clasifLLM v1 plots (4 epochs)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('clasifLLM v1 - Эволюция метрик по эпохам (4 эпохи)', fontsize=16, fontweight='bold')

    epochs_v1 = [d['epoch'] for d in v1_data]

    axes[0,0].plot(epochs_v1, [d['val_loss'] for d in v1_data], 'b-', linewidth=2, label='Val Loss')
    axes[0,0].plot(epochs_v1, [d['train_loss'] for d in v1_data], 'b--', linewidth=2, label='Train Loss')
    axes[0,0].set_title('Loss Curves', fontweight='bold')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Loss')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(epochs_v1, [d['val_consistent_acc'] for d in v1_data], 'purple', linewidth=2, label='Consistent')
    axes[0,1].plot(epochs_v1, [d['val_correct_acc'] for d in v1_data], 'orange', linewidth=2, label='Correct')
    axes[0,1].plot(epochs_v1, [d['val_useful_acc'] for d in v1_data], 'green', linewidth=2, label='Useful')
    axes[0,1].set_title('Accuracy Metrics', fontweight='bold')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('Accuracy')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    axes[1,0].plot(epochs_v1, [d['val_consistent_f1'] for d in v1_data], 'purple', linewidth=2, label='Consistent F1')
    axes[1,0].plot(epochs_v1, [d['val_correct_f1'] for d in v1_data], 'orange', linewidth=2, label='Correct F1')
    axes[1,0].plot(epochs_v1, [d['val_useful_f1'] for d in v1_data], 'green', linewidth=2, label='Useful F1')
    axes[1,0].set_title('F1 Scores', fontweight='bold')
    axes[1,0].set_xlabel('Epoch')
    axes[1,0].set_ylabel('F1 Score')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)

    axes[1,1].plot(epochs_v1, [d['val_bertscore'] for d in v1_data], 'blue', linewidth=2, label='BERTScore')
    axes[1,1].plot(epochs_v1, [d['val_bleu'] for d in v1_data], 'red', linewidth=2, label='BLEU')
    axes[1,1].set_title('Code Quality Metrics', fontweight='bold')
    axes[1,1].set_xlabel('Epoch')
    axes[1,1].set_ylabel('Score')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('clasifLLM_v1_epoch_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

    # clasifLLM v3 plots (10 epochs)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('clasifLLM v3 - Эволюция метрик по эпохам (10 эпох)', fontsize=16, fontweight='bold')

    epochs_v3 = [d['epoch'] for d in v3_data]

    # Loss plots
    axes[0,0].plot(epochs_v3, [d['val_loss'] for d in v3_data], 'b-', linewidth=2, label='Val Loss')
    axes[0,0].plot(epochs_v3, [d['train_loss'] for d in v3_data], 'b--', linewidth=2, label='Train Loss')
    axes[0,0].set_title('Loss Curves', fontweight='bold')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Loss')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Component losses
    axes[0,1].plot(epochs_v3, [d['train_cls_loss'] for d in v3_data], 'r-', linewidth=2, label='CLS Loss')
    axes[0,1].plot(epochs_v3, [d['train_contrastive_loss'] for d in v3_data], 'g-', linewidth=2, label='Contrastive Loss')
    axes[0,1].set_title('Loss Components', fontweight='bold')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('Loss')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    # Accuracy plots
    axes[0,2].plot(epochs_v3, [d['val_consistent_acc'] for d in v3_data], 'purple', linewidth=2, label='Consistent')
    axes[0,2].plot(epochs_v3, [d['val_correct_acc'] for d in v3_data], 'orange', linewidth=2, label='Correct')
    axes[0,2].plot(epochs_v3, [d['val_useful_acc'] for d in v3_data], 'green', linewidth=2, label='Useful')
    axes[0,2].set_title('Accuracy Metrics', fontweight='bold')
    axes[0,2].set_xlabel('Epoch')
    axes[0,2].set_ylabel('Accuracy')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)

    # F1 scores
    axes[1,0].plot(epochs_v3, [d['val_consistent_f1'] for d in v3_data], 'purple', linewidth=2, label='Consistent F1')
    axes[1,0].plot(epochs_v3, [d['val_correct_f1'] for d in v3_data], 'orange', linewidth=2, label='Correct F1')
    axes[1,0].plot(epochs_v3, [d['val_useful_f1'] for d in v3_data], 'green', linewidth=2, label='Useful F1')
    axes[1,0].set_title('F1 Scores', fontweight='bold')
    axes[1,0].set_xlabel('Epoch')
    axes[1,0].set_ylabel('F1 Score')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)

    # Code quality metrics
    axes[1,1].plot(epochs_v3, [d['val_bertscore'] for d in v3_data], 'blue', linewidth=2, label='BERTScore')
    axes[1,1].plot(epochs_v3, [d['val_bleu'] for d in v3_data], 'red', linewidth=2, label='BLEU')
    axes[1,1].set_title('Code Quality Metrics', fontweight='bold')
    axes[1,1].set_xlabel('Epoch')
    axes[1,1].set_ylabel('Score')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)

    # Balanced accuracy
    axes[1,2].plot(epochs_v3, [d['val_consistent_balanced_accuracy'] for d in v3_data], 'purple', linewidth=2, label='Consistent Balanced')
    axes[1,2].plot(epochs_v3, [d['val_correct_balanced_accuracy'] for d in v3_data], 'orange', linewidth=2, label='Correct Balanced')
    axes[1,2].plot(epochs_v3, [d['val_useful_balanced_accuracy'] for d in v3_data], 'green', linewidth=2, label='Useful Balanced')
    axes[1,2].set_title('Balanced Accuracy', fontweight='bold')
    axes[1,2].set_xlabel('Epoch')
    axes[1,2].set_ylabel('Balanced Accuracy')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('clasifLLM_v3_epoch_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

    # clasifNN plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('clasifNN - Эволюция метрик по эпохам (15 эпох)', fontsize=16, fontweight='bold')

    epochs_nn = [d['epoch'] for d in nn_data]

    axes[0,0].plot(epochs_nn, [d['val_loss'] for d in nn_data], 'b-', linewidth=2, label='Val Loss')
    axes[0,0].plot(epochs_nn, [d['train_loss'] for d in nn_data], 'b--', linewidth=2, label='Train Loss')
    axes[0,0].set_title('Loss Curves', fontweight='bold')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Loss')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(epochs_nn, [d['val_consistent_acc'] for d in nn_data], 'purple', linewidth=2, label='Consistent')
    axes[0,1].plot(epochs_nn, [d['val_correct_acc'] for d in nn_data], 'orange', linewidth=2, label='Correct')
    axes[0,1].plot(epochs_nn, [d['val_useful_acc'] for d in nn_data], 'green', linewidth=2, label='Useful')
    axes[0,1].set_title('Accuracy Metrics', fontweight='bold')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('Accuracy')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    axes[1,0].plot(epochs_nn, [d['val_consistent_f1'] for d in nn_data], 'purple', linewidth=2, label='Consistent F1')
    axes[1,0].plot(epochs_nn, [d['val_correct_f1'] for d in nn_data], 'orange', linewidth=2, label='Correct F1')
    axes[1,0].plot(epochs_nn, [d['val_useful_f1'] for d in nn_data], 'green', linewidth=2, label='Useful F1')
    axes[1,0].set_title('F1 Scores', fontweight='bold')
    axes[1,0].set_xlabel('Epoch')
    axes[1,0].set_ylabel('F1 Score')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)

    axes[1,1].plot(epochs_nn, [d['val_bertscore'] for d in nn_data], 'blue', linewidth=2, label='BERTScore')
    axes[1,1].plot(epochs_nn, [d['val_bleu'] for d in nn_data], 'red', linewidth=2, label='BLEU')
    axes[1,1].set_title('Code Quality Metrics', fontweight='bold')
    axes[1,1].set_xlabel('Epoch')
    axes[1,1].set_ylabel('Score')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('clasifNN_epoch_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    create_individual_plots()
    print("Графики сохранены в файлы:")
    print("- clasifLLM_v2_epoch_plots.png")
    print("- clasifLLM_v1_epoch_plots.png")
    print("- clasifLLM_v3_epoch_plots.png")
    print("- clasifNN_epoch_plots.png")
