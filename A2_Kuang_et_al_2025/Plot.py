import numpy as np
from matplotlib import pyplot as plt

def plot_output_and_label(label, output, filename):
    # Convert to NumPy arrays
    output = np.asarray(output)  # Shape: (N,) or (N, 1), predictions
    label = np.asarray(label)    # Shape: (N,) or (N, 1), true labels

    # Save data to CSV for reference
    with open(f'{filename}_data.csv', 'w') as f:
        f.write('Index,Label,Output\n')
        for i, (lbl, out) in enumerate(zip(label.flatten(), output.flatten())):
            f.write(f'{i},{lbl},{out}\n')

    # Sort by label for better visualization
    sorted_indices = np.argsort(label, axis=0).squeeze()
    sorted_label = label[sorted_indices]  # Shape: (N,)
    sorted_output = output[sorted_indices]  # Shape: (N,)

    indices = range(len(sorted_label))  # X-axis indices

    plt.figure(figsize=(8, 6))
    plt.scatter(indices, sorted_output, label='Output', alpha=0.6)  # Scatter plot of predictions
    plt.scatter(indices, sorted_label, label='Label', alpha=0.6)   # Scatter plot of labels
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.title('Output vs Label')
    plt.legend()
    plt.savefig(f'{filename}.png')  # Save plot as PNG
    plt.close('all')