import numpy as np
import matplotlib.pyplot as plt
import torch                                    # Just used to load mnist dataset for testing
from torchvision import datasets, transforms    # Just used to load mnist dataset for testing
from src.neural_networks import NeuralNetwork
from src.layers import Convolution, Linear, Flatten, Dropout
from src.activations import ReLU, Softmax
from src.cost_functions import CrossEntropy

np.random.seed(12)
torch.manual_seed(12)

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
    x_val = test_dataset.data.numpy()[:, None, :, :].astype(np.float32) / 255.0
    y_val = test_dataset.targets.numpy()

    return x_train, y_train, x_val, y_val

x_train, y_train, x_val, y_val = load_mnist_data()
print(f"Data loaded: {x_train.shape[0]} training samples, {x_val.shape[0]} validation samples.")

# Update layers to include two convolutions and new activations
layers = [
    Convolution(kernel_size=3, depth=3, stride=1, lr=0.01),  # (1,28,28) -> (3,26,26)
    ReLU(),
    Dropout(rate=0.2),
    Flatten(),  # (3,26,26) -> (3*26*26,)
    Linear(in_features=3*26*26, out_features=50, lr=0.01),
    ReLU(),
    Dropout(rate=0.5),
    Linear(in_features=50, out_features=10, lr=0.01),
    Softmax()
]

# Update the cost function
cost_function = CrossEntropy
cnn = NeuralNetwork(layers, cost_function)

num_epochs = 10

# Accuracy calculation
def calculate_accuracy(model, x_data, y_data):
    predictions = []
    for i in range(0, x_data.shape[0], 32):
        x_batch = x_data[i:i+32]
        preds = model.forward(x_batch)
        predictions.extend(np.argmax(preds, axis=1))
    predictions = np.array(predictions)
    accuracy = np.mean(predictions == y_data)
    return accuracy

# Loss calculation for a dataset
def calculate_loss(model, x_data, y_data, cost_function):
    losses = []
    for i in range(0, x_data.shape[0], 32):
        x_batch = x_data[i:i+32]
        y_batch = y_data[i:i+32]
        preds = model.forward(x_batch)
        loss = cost_function.cost(preds, y_batch)
        losses.append(loss)
    return np.mean(losses)


# Track accuracy and losses
train_accuracies = []
val_accuracies = []
train_losses = []
val_losses = []

# Training loop
for epoch in range(num_epochs):
    epoch_loss = 0
    # Single batch SGD
    for i in range(x_train.shape[0]):
        x_sample = x_train[i:i+1]
        y_sample = y_train[i:i+1]
        loss = cnn.train_batch(x_sample, y_sample)
        epoch_loss += loss
    train_acc = calculate_accuracy(cnn, x_train, y_train)
    val_acc = calculate_accuracy(cnn, x_val, y_val)
    train_loss = epoch_loss / x_train.shape[0]
    val_loss = calculate_loss(cnn, x_val, y_val, cost_function)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {train_loss:.6f} - Training Acc: {train_acc * 100:.2f}% - Val Acc: {val_acc * 100:.2f}% - Val Loss: {val_loss:.6f}")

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