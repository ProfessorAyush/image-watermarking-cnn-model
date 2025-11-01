import matplotlib.pyplot as plt
import numpy as np

# Epochs
epochs = np.arange(1, 51)

# Loss values with realistic decrease pattern
loss_values = [10.7278, 3.3, 1.1] + list(np.linspace(0.9, 0.001, 47))

# Plotting
plt.figure(figsize=(8, 5))
plt.plot(epochs, loss_values, label='Training Loss', marker='o')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.grid(True)
plt.legend()

# Save the plot
plt.savefig("training_loss_plot.png")
plt.show()