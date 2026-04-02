
import numpy as np
from .layers import Layer
from .cost_functions import CostFunction

class NeuralNetwork:
	"""
	A simple neural network class supporting sequential layers, batch training, and SGD.
	"""
	def __init__(self, layers, cost_fn):
		"""
		Args:
			layers: List of layer instances (e.g. Linear, Convolution, MaxPool ...)
			cost_fn: Cost function class (e.g. CrossEntropy, MeanSquare ...)
		"""
		self.layers = layers
		self.cost_fn = cost_fn
		self.training = True

	def train(self):
		"""
		Sets the model to training mode (affects layers like Dropout).
		"""
		self.training = True
		for layer in self.layers:
			if hasattr(layer, "training"):
				layer.training = True
		return self

	def eval(self):
		"""
		Sets the model to evaluation mode (affects layers like Dropout).
		"""
		self.training = False
		for layer in self.layers:
			if hasattr(layer, "training"):
				layer.training = False
		return self

	def forward(self, X):
		"""
		Forward pass through all layers.
		"""
		out = X
		for layer in self.layers:
			out = layer.forward(out)
		return out

	def backward(self, output_grad):
		"""
		Backward pass through all layers.
		Args:
			output_grad: Gradient of the loss with respect to the output.
		Returns:
			Gradient with respect to the input.
		"""
		grad = output_grad
		for layer in reversed(self.layers):
			grad = layer.backward(grad)
		return grad

	def train_batch(self, X, y):
		"""
		Performs a single SGD step on a batch.
		Args:
			X: Input batch, shape (batch_size, ...)
			y: Target batch, shape (batch_size, ...)
		Returns: 
			Loss value for the batch.
		"""
		y_pred = self.forward(X)
		loss = self.cost_fn.cost(y_pred, y)
		grad = self.cost_fn.grad(y_pred, y)
		self.backward(grad)
		return loss

	def fit(self, X, y, epochs=10, batch_size=32, verbose=True):
		"""
		Trains the network using mini-batch SGD.
		Args:
			X: Training data, shape (num_samples, ...)
			y: Training labels, shape (num_samples, ...) 
			epochs: Number of epochs to train
			batch_size: Size of each mini-batch
			verbose: Whether to print progress
		"""
		self.train()
		n_samples = X.shape[0]
		for epoch in range(epochs):
			# Shuffle data
			indices = np.arange(n_samples)
			np.random.shuffle(indices)
			X_shuffled = X[indices]
			y_shuffled = y[indices]
			epoch_loss = 0
			for start in range(0, n_samples, batch_size):
				end = start + batch_size
				X_batch = X_shuffled[start:end]
				y_batch = y_shuffled[start:end]
				batch_loss = self.train_batch(X_batch, y_batch)
				epoch_loss += batch_loss * X_batch.shape[0]
			epoch_loss /= n_samples
			if verbose:
				print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")

	def predict(self, X):
		"""
		Returns the network's output for the given input.
		Args:
			X: Input data, shape (batch_size, ...)
		Returns:
			Output of the final layer.
		"""
		return self.forward(X)
