import numpy as np
import matplotlib.pyplot as plt
import torch                                    # Just used to load mnist dataset for testing
from torchvision import datasets, transforms    # Just used to load mnist dataset for testing
from src.neural_networks import NeuralNetwork
from src.layers import Convolution, Linear, Flatten, Dropout, MaxPool
from src.activations import ReLU
from src.cost_functions import CrossEntropyWithLogits

np.random.seed(12)
torch.manual_seed(12)

TRAIN_FRACTION = 0.1  # use 10% of the official MNIST training set
TEST_FRACTION = 0.1   # use 10% of the official MNIST test set
TRAIN_VAL_RATIO = 0.9 # split within the (subsampled) training set: 90% train, 10% val

# Load and preprocess MNIST data
def load_mnist_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root="./data", train=False, transform=transform, download=True)

    # Preprocess data, normalize and reshape it
    x_train = train_dataset.data.numpy()[:, None, :, :].astype(np.float32) / 255.0
    y_train = train_dataset.targets.numpy()
    x_test = test_dataset.data.numpy()[:, None, :, :].astype(np.float32) / 255.0
    y_test = test_dataset.targets.numpy()

    return x_train, y_train, x_test, y_test

x_train_full, y_train_full, x_test_full, y_test_full = load_mnist_data()

train_total = x_train_full.shape[0]
test_total = x_test_full.shape[0]

use_train_n = max(1, int(train_total * TRAIN_FRACTION))
use_test_n = max(1, int(test_total * TEST_FRACTION))

train_subset_idx = np.random.permutation(train_total)[:use_train_n]
test_subset_idx = np.random.permutation(test_total)[:use_test_n]

x_train_subset = x_train_full[train_subset_idx]
y_train_subset = y_train_full[train_subset_idx]
x_test, y_test = x_test_full[test_subset_idx], y_test_full[test_subset_idx]

train_n = max(1, int(use_train_n * TRAIN_VAL_RATIO))
val_n = use_train_n - train_n
train_val_perm = np.random.permutation(use_train_n)

train_idx = train_val_perm[:train_n]
val_idx = train_val_perm[train_n:]

x_train, y_train = x_train_subset[train_idx], y_train_subset[train_idx]
x_val, y_val = x_train_subset[val_idx], y_train_subset[val_idx]

print(
    f"Data loaded: {x_train.shape[0]} train, {x_val.shape[0]} val, {x_test.shape[0]} test "
    f"(train {use_train_n}/{train_total}, test {use_test_n}/{test_total})"
)

# Default model config
layers = [
    Convolution(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1, lr=0.01),  # (1,28,28) -> (8,28,28)
    ReLU(),
    MaxPool(pool_size=2, stride=2),  # (8,28,28) -> (8,14,14)

    Convolution(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1, lr=0.01),  # (8,14,14) -> (16,14,14)
    ReLU(),
    MaxPool(pool_size=2, stride=2),  # (16,14,14) -> (16,7,7)

    Flatten(),  # (16,7,7) -> (16*7*7,)
    Linear(in_features=16*7*7, out_features=64, lr=0.01),
    ReLU(),
    Dropout(rate=0.2),
    Linear(in_features=64, out_features=10, lr=0.01)  # logits
]

# Update the cost function
cost_function = CrossEntropyWithLogits
cnn = NeuralNetwork(layers, cost_function)

num_epochs = 10
batch_size = 64

# Accuracy calculation
def calculate_accuracy(model, x_data, y_data):
    model.eval()
    predictions = []
    for i in range(0, x_data.shape[0], batch_size):
        x_batch = x_data[i:i+batch_size]
        logits = model.forward(x_batch)
        predictions.extend(np.argmax(logits, axis=1))
    predictions = np.array(predictions)
    accuracy = np.mean(predictions == y_data)
    return accuracy

# Loss calculation for a dataset
def calculate_loss(model, x_data, y_data, cost_function):
    model.eval()
    losses = []
    for i in range(0, x_data.shape[0], batch_size):
        x_batch = x_data[i:i+batch_size]
        y_batch = y_data[i:i+batch_size]
        logits = model.forward(x_batch)
        loss = cost_function.cost(logits, y_batch)
        losses.append(loss)
    return np.mean(losses)


# Track accuracy and losses
train_accuracies = []
val_accuracies = []
train_losses = []
val_losses = []

# Training loop
for epoch in range(num_epochs):
    cnn.train()
    epoch_loss = 0
    indices = np.arange(x_train.shape[0])
    np.random.shuffle(indices)
    x_shuffled = x_train[indices]
    y_shuffled = y_train[indices]

    for i in range(0, x_shuffled.shape[0], batch_size):
        x_batch = x_shuffled[i:i+batch_size]
        y_batch = y_shuffled[i:i+batch_size]
        loss = cnn.train_batch(x_batch, y_batch)
        epoch_loss += loss * x_batch.shape[0]

    train_acc = calculate_accuracy(cnn, x_train, y_train)
    val_acc = calculate_accuracy(cnn, x_val, y_val)
    train_loss = epoch_loss / x_train.shape[0]
    val_loss = calculate_loss(cnn, x_val, y_val, cost_function)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {train_loss:.6f} - Training Acc: {train_acc * 100:.2f}% - Val Acc: {val_acc * 100:.2f}% - Val Loss: {val_loss:.6f}")

# Final test set evaluation
test_acc = calculate_accuracy(cnn, x_test, y_test)
test_loss = calculate_loss(cnn, x_test, y_test, cost_function)
print(f"Test Acc: {test_acc * 100:.2f}% - Test Loss: {test_loss:.6f}")

# Plot accuracy curve
epochs = np.arange(1, num_epochs + 1)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs, train_accuracies, label='Training Accuracy')
plt.plot(epochs, val_accuracies, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()

# Plot loss curve
plt.subplot(1, 2, 2)
plt.plot(epochs, train_losses, label='Training Loss')
plt.plot(epochs, val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()

plt.tight_layout()
plt.show()