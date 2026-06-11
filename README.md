# CNN-from-scratch

This project is an implementation of a Convolutional Neural Network built mostly from scratch using only NumPy and a bit of SciPy. The goal is to help me understand the inner workings of neural networks and deep learning, without relying on high-level libraries like TensorFlow or PyTorch for the core computations.

## What this project does
- Implements a CNN model, including:
   - **Convolution (2D)**:
      - Multi-channel conv weights shaped `(out_channels, in_channels, k, k)`
      - Supports stride + padding
      - Correct backward pass (gradients w.r.t. inputs, weights, and bias)
   - **MaxPool (2D)**:
      - Stores argmax positions per window for a correct backward pass
      - Optional padding
   - **Linear (fully connected)** + **Flatten**
   - **Activations**: ReLU, plus optional Tanh/Sigmoid/Softmax for experimentation
   - **Dropout**:
      - Real dropout mask during training (inverted dropout scaling)
      - Automatically disabled in eval mode
   - **Loss**:
      - `CrossEntropyWithLogits`
      - Also includes MSE / MAE / CrossEntropy (probabilities) for experimentation
   - **Training loop utilities**:
      - Mini-batch SGD
      - Tracks and plots training/validation accuracy and loss per epoch

## How to use
1. Install dependencies:
   ```
   # Note: torch and torchvision are only used for loading the MNIST dataset.
   pip install numpy matplotlib torch torchvision
   ```
2. Run the training script:
   ```
   python mnist.py
   ```

## Project structure
- `src/` — All core model and layer code
- `mnist.py` — Main training and evaluation script
- `data/` — MNIST dataset

## Training Visualized

The following plot shows the training and validation accuracy and loss per epoch for the CNN trained on MNIST using the default configuration:

- **Model (default in `mnist.py`)**:
   - `Convolution(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1)`
   - `ReLU`
   - `MaxPool(pool_size=2, stride=2)`
   - `Convolution(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)`
   - `ReLU`
   - `MaxPool(pool_size=2, stride=2)`
   - `Flatten`
   - `Linear(16*7*7 -> 64)`
   - `ReLU`
   - `Dropout(rate=0.2)`
   - `Linear(64 -> 10)`
- **Loss**: `CrossEntropyWithLogits`
- **Optimizer**: simple SGD (each layer updates its own parameters in `backward`)
- **Batch size**: 64
- **Learning rate**: 0.01
- **Epochs**: 10
- **Data split**: uses the official MNIST train/test split. By default `mnist.py` subsamples **10% of train** and **10% of test**, then splits the (subsampled) train into **train/val = 9:1**.

The plot shows a decrease in the cost function over time, indicating that the model is learning. Both training and validation accuracy improve as the loss decreases, showing that the network is able to generalize to unseen data.


![Training and Validation Accuracy/Loss per Epoch](figures/Figure_1.png)

## Comparing with PyTorch

For reference and benchmarking, you can compare the performance of this from-scratch CNN with a version that I implemented in PyTorch. You should be able to get comparable accuracy, but this version is significantly slower (since it doesn't get GPU acceleration and is much less optimized). See my PyTorch implementation here: [CNN-with-PyTorch](https://github.com/KevinZhiyuanDing/CNN-with-PyTorch)
