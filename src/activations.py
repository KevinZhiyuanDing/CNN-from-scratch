import numpy as np


class Activations:
    """
    Base class for activation functions in neural networks.
    """

    @staticmethod
    def forward(self, X):
        """
        Performs the forward pass of the activation function.
        """        
        raise NotImplementedError

    @staticmethod
    def backward(self, output_grad):
        """
        Performs the backward pass for the activation function.
        """        
        raise NotImplementedError


class ReLU(Activations):
    def forward(self, X):
        self.X = X
        return np.maximum(0, X)

    def backward(self, output_grad):
        return output_grad * (self.X > 0)


class Tanh(Activations):
    def forward(self, X):
        self.X = X
        return np.tanh(X)

    def backward(self, output_grad):
        return output_grad * (1 - np.tanh(self.X) ** 2)


class Sigmoid(Activations):
    def forward(self, X):
        self.X = X
        self.out = 1 / (1 + np.exp(-X))
        return self.out

    def backward(self, output_grad):
        return output_grad * self.out * (1 - self.out)


class Softmax(Activations):
    def forward(self, X):
        """
        Forward pass for Softmax activation.
        Applies softmax along the last axis (usually classes). Handles batch or single sample.
        """
        exp_X = np.exp(X - np.max(X, axis=-1, keepdims=True))
        self.out = exp_X / np.sum(exp_X, axis=-1, keepdims=True)
        return self.out

    def backward(self, output_grad):
        """
        Backward pass for Softmax activation.
        Computes the gradient using the Jacobian matrix for each sample in batch.
        """
        if self.out.ndim == 1:
            s = self.out
            g = output_grad
            jacobian = np.diag(s) - np.outer(s, s)
            return jacobian @ g
        else:
            grad_input = np.empty_like(self.out)
            for i, (s, g) in enumerate(zip(self.out, output_grad)):
                jacobian = np.diag(s) - np.outer(s, s)
                grad_input[i] = jacobian @ g
            return grad_input
