import numpy as np
from scipy import signal

class Layer:
    """
    Base class for all neural network layers.
    """
    def forward(self, inputs):
        """
        Computes the output of the layer for the given input.
        """
        raise NotImplementedError

    def backward(self, output_grad):
        """
        Computes the gradient of the loss with respect to the input of the layer.
        """
        raise NotImplementedError

    def He_init(self, weights, biases):
        """
        Initializes weights using He initialization. (He et al., 2015)
        """
        self.weights = np.random.randn(*weights.shape) * np.sqrt(2. / weights.shape[0])
        self.biases = np.zeros_like(biases)


class Flatten(Layer):
    def forward(self, inputs):
        """
        Flattens input to (batch_size, features).
        """
        self.input_shape = inputs.shape
        return inputs.reshape(inputs.shape[0], -1)

    def backward(self, output_grad):
        """
        Reshapes gradient back to input shape.
        """
        return output_grad.reshape(self.input_shape)

class Linear(Layer):
    def __init__(self, in_features, out_features, lr=0.01, debug=False):
        super().__init__()
        self.weights = np.ones((in_features, out_features))
        self.biases = np.ones((1, out_features))
        if not debug:
            self.He_init(self.weights, self.biases)
        self.lr = lr

    def forward(self, inputs):
        """
        Computes the output of a fully connected layer.
        """
        self.inputs = inputs
        if inputs.ndim == 1:
            return np.dot(inputs, self.weights) + self.biases.squeeze(0)
        else:
            return np.dot(inputs, self.weights) + self.biases

    def backward(self, output_grad):
        """
        Backward pass for the linear layer. Computes gradients and updates weights.
        """
        if output_grad.ndim == 1:
            weight_grad = np.outer(self.inputs, output_grad)
            bias_grad = output_grad
            input_grad = np.dot(output_grad, self.weights.T)
        else:
            weight_grad = np.dot(self.inputs.T, output_grad)
            bias_grad = np.sum(output_grad, axis=0, keepdims=True)
            input_grad = np.dot(output_grad, self.weights.T)
        self.weights -= self.lr * weight_grad
        self.biases -= self.lr * bias_grad
        return input_grad

class Convolution(Layer):
    def __init__(self, kernel_size, depth, stride=1, lr=0.01, debug=False):
        super().__init__()
        # self.weights shape: (depth, kernel_size, kernel_size)
        # self.biases shape: (depth, 1)
        self.weights = np.ones((depth, kernel_size, kernel_size))
        self.biases = np.ones((depth, 1))
        if not debug:
            self.He_init(self.weights, self.biases)
        self.kernel_size = kernel_size
        self.depth = depth
        self.stride = stride
        self.lr = lr

    def forward(self, inputs):
        """
        Forward pass for a convolutional layer.
        """
        self.inputs = inputs
        if inputs.ndim == 3:
            # Single sample, add batch dim
            inputs = inputs[None, ...]
        batch_size, channels, in_height, in_width = inputs.shape
        out_height = (in_height - self.kernel_size) // self.stride + 1
        out_width = (in_width - self.kernel_size) // self.stride + 1
        output = np.zeros((batch_size, self.depth, out_height, out_width))
        for b in range(batch_size):
            for d in range(self.depth):
                for c in range(channels):
                    output[b, d] += signal.correlate2d(
                        inputs[b, c], self.weights[d, :, :], mode='valid'
                    )[::self.stride, ::self.stride]
                output[b, d] += self.biases[d]
        self.outputs = output
        return output

    def backward(self, output_grad):
        """
        Backward pass for the convolutional layer. Computes gradients and updates weights.
        """
        inputs = self.inputs
        if inputs.ndim == 3:
            inputs = inputs[None, ...]
        batch_size, channels, in_height, in_width = inputs.shape
        weight_grad = np.zeros_like(self.weights)
        bias_grad = np.zeros_like(self.biases)
        input_grad = np.zeros_like(inputs)

        for b in range(batch_size):
            for d in range(self.depth):
                bias_grad[d] += np.sum(output_grad[b, d])
                for c in range(channels):
                    weight_grad[d] += signal.correlate2d(
                        inputs[b, c], output_grad[b, d], mode='valid'
                    )
                    input_grad[b, c] += signal.convolve2d(
                        output_grad[b, d], self.weights[d], mode='full'
                    )

        self.weights -= self.lr * weight_grad
        self.biases -= self.lr * bias_grad
        if self.inputs.ndim == 3:
            return input_grad[0]
        return input_grad
    
class MaxPool(Layer):
    def __init__(self, pool_size, stride=None, padding=0, debug=False):
        super().__init__()
        self.pool_size = pool_size
        self.stride = stride if stride is not None else pool_size
        self.padding = padding
        self.debug = debug

    def forward(self, inputs):
        """
        Forward pass for 2D max pooling layer.
        """
        self.inputs = inputs
        if inputs.ndim == 3:
            inputs = inputs[None, ...]
        batch_size, channels, in_height, in_width = inputs.shape
        pool_size = self.pool_size
        stride = self.stride
        out_height = (in_height - pool_size) // stride + 1
        out_width = (in_width - pool_size) // stride + 1
        output = np.zeros((batch_size, channels, out_height, out_width))
        self.max_indices = np.zeros_like(inputs, dtype=bool)
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        h_start = i * stride
                        h_end = h_start + pool_size
                        w_start = j * stride
                        w_end = w_start + pool_size
                        window = inputs[b, c, h_start:h_end, w_start:w_end]
                        max_val = np.max(window)
                        output[b, c, i, j] = max_val
                        max_mask = (window == max_val)
                        self.max_indices[b, c, h_start:h_end, w_start:w_end] |= max_mask
        if self.inputs.ndim == 3:
            return output[0]
        return output

    def backward(self, output_grad):
        """
        Backward pass for max pooling layer.
        """
        inputs = self.inputs
        if inputs.ndim == 3:
            inputs = inputs[None, ...]
            output_grad = output_grad[None, ...]
        batch_size, channels, in_height, in_width = inputs.shape
        pool_size = self.pool_size
        stride = self.stride
        out_height = (in_height - pool_size) // stride + 1
        out_width = (in_width - pool_size) // stride + 1
        grad_input = np.zeros_like(inputs)
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        h_start = i * stride
                        h_end = h_start + pool_size
                        w_start = j * stride
                        w_end = w_start + pool_size
                        window = inputs[b, c, h_start:h_end, w_start:w_end]
                        max_val = np.max(window)
                        max_mask = (window == max_val)
                        grad = output_grad[b, c, i, j]
                        grad_input[b, c, h_start:h_end, w_start:w_end] += grad * max_mask
        if self.inputs.ndim == 3:
            return grad_input[0]
        return grad_input
    
class Dropout(Layer):
    def __init__(self, rate):
        """
        Dropout layer to randomly set a fraction of inputs to zero during training. Helps prevent overfitting.
        """
        super().__init__()
        self.rate = rate
        self.mask = None

    def forward(self, inputs):
        """
        Applies dropout to the inputs during training.
        """
        return inputs

    def backward(self, output_grad):
        """
        Backward pass for dropout.
        """
        return output_grad * self.mask if self.mask is not None else output_grad


