import json

def load_data():
    """Load training data"""
    v2_data = json.load(open('clasifLLM/v2/artifacts/training_history_llm_v2.json'))
    llm_data = json.load(open('clasifLLM/artifacts/training_history_llm.json'))
    nn_data = json.load(open('clasifNN/improved_artifacts/training_history_fixed.json'))
    return v2_data, llm_data, nn_data

def create_ascii_plot(title, v2_values, llm_values, nn_values, v2_epochs, llm_epochs, nn_epochs, ylabel):
    """Create ASCII plot"""
    print(f"\n{title}")
    print("=" * 60)

    # Normalize values for plotting
    all_values = v2_values + llm_values + nn_values
    min_val, max_val = min(all_values), max(all_values)
    range_val = max_val - min_val if max_val > min_val else 1

    def normalize(val):
        return (val - min_val) / range_val

    width = 50

    # Plot for each model
    models = [
        ("clasifLLM v2", v2_values, v2_epochs, '●'),
        ("clasifLLM v1", llm_values, llm_epochs, '■'),
        ("clasifNN", nn_values, nn_epochs, '▲')
    ]

    for name, values, epochs, symbol in models:
        print(f"\n{name}:")
        for i, (val, epoch) in enumerate(zip(values, epochs)):
            bar_length = int(normalize(val) * width)
            bar = symbol * bar_length
            print("2d")

def main():
    v2_data, llm_data, nn_data = load_data()

    # Validation Loss
    create_ascii_plot(
        "VALIDATION LOSS COMPARISON",
        [d['val_loss'] for d in v2_data],
        [d['val_loss'] for d in llm_data],
        [d['val_loss'] for d in nn_data],
        [d['epoch'] for d in v2_data],
        [d['epoch'] for d in llm_data],
        [d['epoch'] for d in nn_data],
        "Loss"
    )

    # Consistent Accuracy
    create_ascii_plot(
        "CONSISTENT ACCURACY COMPARISON",
        [d['val_consistent_acc'] for d in v2_data],
        [d['val_consistent_acc'] for d in llm_data],
        [d['val_consistent_acc'] for d in nn_data],
        [d['epoch'] for d in v2_data],
        [d['epoch'] for d in llm_data],
        [d['epoch'] for d in nn_data],
        "Accuracy"
    )

    # Useful Accuracy
    create_ascii_plot(
        "USEFUL ACCURACY COMPARISON",
        [d['val_useful_acc'] for d in v2_data],
        [d['val_useful_acc'] for d in llm_data],
        [d['val_useful_acc'] for d in nn_data],
        [d['epoch'] for d in v2_data],
        [d['epoch'] for d in llm_data],
        [d['epoch'] for d in nn_data],
        "Accuracy"
    )

    # BERTScore
    create_ascii_plot(
        "BERTSCORE COMPARISON (Code Quality)",
        [d['val_bertscore'] for d in v2_data],
        [d['val_bertscore'] for d in llm_data],
        [d['val_bertscore'] for d in nn_data],
        [d['epoch'] for d in v2_data],
        [d['epoch'] for d in llm_data],
        [d['epoch'] for d in nn_data],
        "BERTScore"
    )

if __name__ == "__main__":
    main()
