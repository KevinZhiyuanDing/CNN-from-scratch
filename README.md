# CNN-from-scratch

This project is an implementation of a Convolutional Neural Network built mostly from scratch using only NumPy and a bit of SciPy. The goal is to help me understand the inner workings of neural networks and deep learning, without relying on high-level libraries like TensorFlow or PyTorch for the core computations.

## What this project does
- Implements core neural network layers, including:
   - Convolutional layers for feature extraction
   - Linear (fully connected) layers for classification
   - Activation functions: ReLU and Softmax (other activations like Sigmoid and Tanh can be swapped in for experimentation)
   - Dropout layers for regularization
   - Flatten layers to transition from convolutional to linear layers
- Uses the Cross Entropy loss function for multi-class classification (other cost functions like Mean Square Error and Mean Absolute Error are available for testing)
- Trains a CNN to classify handwritten digits from the MNIST dataset
- Tracks and prints both training and validation accuracy and loss at each epoch

## How to use
1. Install dependencies:
   ```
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

## 
## Training Visualized

The following plot shows the training and validation accuracy and loss per epoch for the CNN trained on MNIST using the default configuration:

- Convolutional layers (with ReLU activations)
- Dropout for regularization
- Fully connected (linear) layers
- Cross Entropy loss function
- Optimized with simple SGD
- Learning rate = 0.01
- Trained for 10 epochs

The plot shows a decrease in the cost function over time, indicating that the model is learning. Both training and validation accuracy improve as the loss decreases, showing that the network is able to generalize to unseen data.


![Training and Validation Accuracy/Loss per Epoch](figures/Figure_1.png)

## Comparing with PyTorch

For reference and benchmarking, you can compare the performance of this from-scratch CNN with a version that I implemented in PyTorch, which is faster due to various optimizations. See my PyTorch implementation here: [CNN-with-PyTorch](https://github.com/KevinZhiyuanDing/CNN-with-PyTorch)