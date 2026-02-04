import json
import matplotlib.pyplot as plt
import numpy as np

def load_all_data():
    """Load training data for all versions"""
    v1_data = json.load(open('clasifLLM/artifacts/training_history_llm.json'))
    v2_data = json.load(open('clasifLLM/v2/artifacts/training_history_llm_v2.json'))
    v3_data = json.load(open('clasifLLM/v3/artifacts/training_history_llm_v3.json'))
    nn_data = json.load(open('clasifNN/improved_artifacts/training_history_fixed.json'))
    return v1_data, v2_data, v3_data, nn_data

def create_comparison_plots():
    """Create comparison plots showing all models on the same graphs"""

    v1_data, v2_data, v3_data, nn_data = load_all_data()

    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    # Prepare data
    epochs_v1 = [d['epoch'] for d in v1_data]
    epochs_v2 = [d['epoch'] for d in v2_data]
    epochs_v3 = [d['epoch'] for d in v3_data]
    epochs_nn = [d['epoch'] for d in nn_data]

    # Validation Loss Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(epochs_v1, [d['val_loss'] for d in v1_data], 'o-', color=colors[0], linewidth=2, label='clasifLLM v1', markersize=6)
    plt.plot(epochs_v2, [d['val_loss'] for d in v2_data], 's-', color=colors[1], linewidth=2, label='clasifLLM v2', markersize=6)
    plt.plot(epochs_v3, [d['val_loss'] for d in v3_data], '^-', color=colors[2], linewidth=2, label='clasifLLM v3', markersize=6)
    plt.plot(epochs_nn, [d['val_loss'] for d in nn_data], 'D-', color=colors[3], linewidth=2, label='clasifNN', markersize=6)

    plt.title('Сравнение Validation Loss - Все версии', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Validation Loss', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_val_loss.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Training Loss Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(epochs_v1, [d['train_loss'] for d in v1_data], 'o-', color=colors[0], linewidth=2, label='clasifLLM v1', markersize=6)
    plt.plot(epochs_v2, [d['train_loss'] for d in v2_data], 's-', color=colors[1], linewidth=2, label='clasifLLM v2', markersize=6)
    plt.plot(epochs_v3, [d['train_loss'] for d in v3_data], '^-', color=colors[2], linewidth=2, label='clasifLLM v3', markersize=6)
    plt.plot(epochs_nn, [d['train_loss'] for d in nn_data], 'D-', color=colors[3], linewidth=2, label='clasifNN', markersize=6)

    plt.title('Сравнение Training Loss - Все версии', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_train_loss.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Consistent Accuracy Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(epochs_v1, [d['val_consistent_acc'] for d in v1_data], 'o-', color=colors[0], linewidth=2, label='clasifLLM v1', markersize=6)
    plt.plot(epochs_v2, [d['val_consistent_acc'] for d in v2_data], 's-', color=colors[1], linewidth=2, label='clasifLLM v2', markersize=6)
    plt.plot(epochs_v3, [d['val_consistent_acc'] for d in v3_data], '^-', color=colors[2], linewidth=2, label='clasifLLM v3', markersize=6)
    plt.plot(epochs_nn, [d['val_consistent_acc'] for d in nn_data], 'D-', color=colors[3], linewidth=2, label='clasifNN', markersize=6)

    plt.title('Сравнение Consistent Accuracy - Все версии', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Consistent Accuracy', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_consistent_acc.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Correct Accuracy Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(epochs_v1, [d['val_correct_acc'] for d in v1_data], 'o-', color=colors[0], linewidth=2, label='clasifLLM v1', markersize=6)
    plt.plot(epochs_v2, [d['val_correct_acc'] for d in v2_data], 's-', color=colors[1], linewidth=2, label='clasifLLM v2', markersize=6)
    plt.plot(epochs_v3, [d['val_correct_acc'] for d in v3_data], '^-', color=colors[2], linewidth=2, label='clasifLLM v3', markersize=6)
    plt.plot(epochs_nn, [d['val_correct_acc'] for d in nn_data], 'D-', color=colors[3], linewidth=2, label='clasifNN', markersize=6)

    plt.title('Сравнение Correct Accuracy - Все версии', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Correct Accuracy', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_correct_acc.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Useful Accuracy Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(epochs_v1, [d['val_useful_acc'] for d in v1_data], 'o-', color=colors[0], linewidth=2, label='clasifLLM v1', markersize=6)
    plt.plot(epochs_v2, [d['val_useful_acc'] for d in v2_data], 's-', color=colors[1], linewidth=2, label='clasifLLM v2', markersize=6)
    plt.plot(epochs_v3, [d['val_useful_acc'] for d in v3_data], '^-', color=colors[2], linewidth=2, label='clasifLLM v3', markersize=6)
    plt.plot(epochs_nn, [d['val_useful_acc'] for d in nn_data], 'D-', color=colors[3], linewidth=2, label='clasifNN', markersize=6)

    plt.title('Сравнение Useful Accuracy - Все версии', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Useful Accuracy', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_useful_acc.png', dpi=300, bbox_inches='tight')
    plt.show()

    # BERTScore Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(epochs_v1, [d['val_bertscore'] for d in v1_data], 'o-', color=colors[0], linewidth=2, label='clasifLLM v1', markersize=6)
    plt.plot(epochs_v2, [d['val_bertscore'] for d in v2_data], 's-', color=colors[1], linewidth=2, label='clasifLLM v2', markersize=6)
    plt.plot(epochs_v3, [d['val_bertscore'] for d in v3_data], '^-', color=colors[2], linewidth=2, label='clasifLLM v3', markersize=6)
    plt.plot(epochs_nn, [d['val_bertscore'] for d in nn_data], 'D-', color=colors[3], linewidth=2, label='clasifNN', markersize=6)

    plt.title('Сравнение BERTScore - Все версии', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('BERTScore', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_bertscore.png', dpi=300, bbox_inches='tight')
    plt.show()

    # BLEU Score Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(epochs_v1, [d['val_bleu'] for d in v1_data], 'o-', color=colors[0], linewidth=2, label='clasifLLM v1', markersize=6)
    plt.plot(epochs_v2, [d['val_bleu'] for d in v2_data], 's-', color=colors[1], linewidth=2, label='clasifLLM v2', markersize=6)
    plt.plot(epochs_v3, [d['val_bleu'] for d in v3_data], '^-', color=colors[2], linewidth=2, label='clasifLLM v3', markersize=6)
    plt.plot(epochs_nn, [d['val_bleu'] for d in nn_data], 'D-', color=colors[3], linewidth=2, label='clasifNN', markersize=6)

    plt.title('Сравнение BLEU Score - Все версии', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('BLEU Score', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('comparison_bleu.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    create_comparison_plots()
    print("Сравнительные графики сохранены в файлы:")
    print("- comparison_val_loss.png")
    print("- comparison_train_loss.png")
    print("- comparison_consistent_acc.png")
    print("- comparison_correct_acc.png")
    print("- comparison_useful_acc.png")
    print("- comparison_bertscore.png")
    print("- comparison_bleu.png")
