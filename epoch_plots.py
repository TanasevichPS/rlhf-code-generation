import json

def load_data():
    """Load training data"""
    v2_data = json.load(open('clasifLLM/v2/artifacts/training_history_llm_v2.json'))
    v1_data = json.load(open('clasifLLM/artifacts/training_history_llm.json'))
    v3_data = json.load(open('clasifLLM/v3/artifacts/training_history_llm_v3.json'))
    nn_data = json.load(open('clasifNN/improved_artifacts/training_history_fixed.json'))
    return v2_data, v1_data, v3_data, nn_data

def create_detailed_plots():
    """Create detailed plots for each model showing evolution over epochs"""

    v2_data, v1_data, v3_data, nn_data = load_data()

    print("=" * 80)
    print("ГРАФИКИ ПО ЭПОХАМ: ЭВОЛЮЦИЯ МЕТРИК ПО ВЕРСИЯМ")
    print("=" * 80)

    # clasifLLM v2 plots
    print("\n" + "█" * 60)
    print("CLASIFLLM V2 - ПОДРОБНЫЕ ГРАФИКИ ПО ЭПОХАМ (15 ЭПОХ)")
    print("█" * 60)

    epochs_v2 = [d['epoch'] for d in v2_data]

    metrics_v2 = {
        'val_loss': [d['val_loss'] for d in v2_data],
        'train_loss': [d['train_loss'] for d in v2_data],
        'train_cls_loss': [d['train_cls_loss'] for d in v2_data],
        'train_contrastive_loss': [d['train_contrastive_loss'] for d in v2_data],
        'val_consistent_acc': [d['val_consistent_acc'] for d in v2_data],
        'val_correct_acc': [d['val_correct_acc'] for d in v2_data],
        'val_useful_acc': [d['val_useful_acc'] for d in v2_data],
        'val_bertscore': [d['val_bertscore'] for d in v2_data],
        'val_bleu': [d['val_bleu'] for d in v2_data]
    }

    plot_metric("Validation Loss", epochs_v2, metrics_v2['val_loss'])
    plot_metric("Training Loss", epochs_v2, metrics_v2['train_loss'])
    plot_metric("CLS Loss", epochs_v2, metrics_v2['train_cls_loss'])
    plot_metric("Contrastive Loss", epochs_v2, metrics_v2['train_contrastive_loss'])
    plot_metric("Consistent Accuracy", epochs_v2, metrics_v2['val_consistent_acc'])
    plot_metric("Correct Accuracy", epochs_v2, metrics_v2['val_correct_acc'])
    plot_metric("Useful Accuracy", epochs_v2, metrics_v2['val_useful_acc'])
    plot_metric("BERTScore", epochs_v2, metrics_v2['val_bertscore'])
    plot_metric("BLEU Score", epochs_v2, metrics_v2['val_bleu'])

    # clasifLLM v1 plots
    print("\n" + "█" * 60)
    print("CLASIFLLM V1 - ПОДРОБНЫЕ ГРАФИКИ ПО ЭПОХАМ (4 ЭПОХИ)")
    print("█" * 60)

    epochs_v1 = [d['epoch'] for d in v1_data]

    metrics_v1 = {
        'val_loss': [d['val_loss'] for d in v1_data],
        'train_loss': [d['train_loss'] for d in v1_data],
        'val_consistent_acc': [d['val_consistent_acc'] for d in v1_data],
        'val_correct_acc': [d['val_correct_acc'] for d in v1_data],
        'val_useful_acc': [d['val_useful_acc'] for d in v1_data],
        'val_bertscore': [d['val_bertscore'] for d in v1_data],
        'val_bleu': [d['val_bleu'] for d in v1_data]
    }

    plot_metric("Validation Loss", epochs_v1, metrics_v1['val_loss'])
    plot_metric("Training Loss", epochs_v1, metrics_v1['train_loss'])
    plot_metric("Consistent Accuracy", epochs_v1, metrics_v1['val_consistent_acc'])
    plot_metric("Correct Accuracy", epochs_v1, metrics_v1['val_correct_acc'])
    plot_metric("Useful Accuracy", epochs_v1, metrics_v1['val_useful_acc'])
    plot_metric("BERTScore", epochs_v1, metrics_v1['val_bertscore'])
    plot_metric("BLEU Score", epochs_v1, metrics_v1['val_bleu'])

    # clasifLLM v3 plots
    print("\n" + "█" * 60)
    print("CLASIFLLM V3 - ПОДРОБНЫЕ ГРАФИКИ ПО ЭПОХАМ (10 ЭПОХ)")
    print("█" * 60)

    epochs_v3 = [d['epoch'] for d in v3_data]

    metrics_v3 = {
        'val_loss': [d['val_loss'] for d in v3_data],
        'train_loss': [d['train_loss'] for d in v3_data],
        'train_cls_loss': [d['train_cls_loss'] for d in v3_data],
        'train_contrastive_loss': [d['train_contrastive_loss'] for d in v3_data],
        'val_consistent_acc': [d['val_consistent_acc'] for d in v3_data],
        'val_correct_acc': [d['val_correct_acc'] for d in v3_data],
        'val_useful_acc': [d['val_useful_acc'] for d in v3_data],
        'val_bertscore': [d['val_bertscore'] for d in v3_data],
        'val_bleu': [d['val_bleu'] for d in v3_data]
    }

    plot_metric("Validation Loss", epochs_v3, metrics_v3['val_loss'])
    plot_metric("Training Loss", epochs_v3, metrics_v3['train_loss'])
    plot_metric("CLS Loss", epochs_v3, metrics_v3['train_cls_loss'])
    plot_metric("Contrastive Loss", epochs_v3, metrics_v3['train_contrastive_loss'])
    plot_metric("Consistent Accuracy", epochs_v3, metrics_v3['val_consistent_acc'])
    plot_metric("Correct Accuracy", epochs_v3, metrics_v3['val_correct_acc'])
    plot_metric("Useful Accuracy", epochs_v3, metrics_v3['val_useful_acc'])
    plot_metric("BERTScore", epochs_v3, metrics_v3['val_bertscore'])
    plot_metric("BLEU Score", epochs_v3, metrics_v3['val_bleu'])

    # clasifNN plots
    print("\n" + "█" * 60)
    print("CLASIFNN - ПОДРОБНЫЕ ГРАФИКИ ПО ЭПОХАМ (15 ЭПОХ)")
    print("█" * 60)

    epochs_nn = [d['epoch'] for d in nn_data]

    metrics_nn = {
        'val_loss': [d['val_loss'] for d in nn_data],
        'train_loss': [d['train_loss'] for d in nn_data],
        'val_consistent_acc': [d['val_consistent_acc'] for d in nn_data],
        'val_correct_acc': [d['val_correct_acc'] for d in nn_data],
        'val_useful_acc': [d['val_useful_acc'] for d in nn_data],
        'val_bertscore': [d['val_bertscore'] for d in nn_data],
        'val_bleu': [d['val_bleu'] for d in nn_data]
    }

    plot_metric("Validation Loss", epochs_nn, metrics_nn['val_loss'])
    plot_metric("Training Loss", epochs_nn, metrics_nn['train_loss'])
    plot_metric("Consistent Accuracy", epochs_nn, metrics_nn['val_consistent_acc'])
    plot_metric("Correct Accuracy", epochs_nn, metrics_nn['val_correct_acc'])
    plot_metric("Useful Accuracy", epochs_nn, metrics_nn['val_useful_acc'])
    plot_metric("BERTScore", epochs_nn, metrics_nn['val_bertscore'])
    plot_metric("BLEU Score", epochs_nn, metrics_nn['val_bleu'])

def plot_metric(title, epochs, values, width=50):
    """Plot a single metric as ASCII chart"""
    print(f"\n{title}:")
    print("-" * 40)

    # Find min/max for scaling
    min_val, max_val = min(values), max(values)
    range_val = max_val - min_val if max_val != min_val else 1

    for epoch, val in zip(epochs, values):
        # Normalize to 0-1 range
        normalized = (val - min_val) / range_val
        bar_length = int(normalized * width)

        # Create bar with different characters for different ranges
        if normalized < 0.3:
            bar = "." * bar_length
        elif normalized < 0.7:
            bar = "o" * bar_length
        else:
            bar = "O" * bar_length

        # Print epoch, value and bar
        print(f"{epoch:2d}: {val:.4f} {bar}")

if __name__ == "__main__":
    create_detailed_plots()
