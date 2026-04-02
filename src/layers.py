import numpy as np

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
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, lr=0.01, debug=False):
        super().__init__()
        # Standard conv weights: (out_channels, in_channels, kernel_size, kernel_size)
        # Standard conv bias: (out_channels,)
        self.weights = np.ones((out_channels, in_channels, kernel_size, kernel_size))
        self.biases = np.ones((out_channels,))
        if not debug:
            fan_in = in_channels * kernel_size * kernel_size
            self.weights = np.random.randn(*self.weights.shape) * np.sqrt(2.0 / fan_in)
            self.biases = np.zeros_like(self.biases)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.lr = lr
        self.input_was_single = False

    def _im2col(self, padded_inputs, out_height, out_width):
        """
        Converts (N, C, H_p, W_p) into im2col matrix for convolution.

        Returns:
            cols: (N, C * k * k, out_height * out_width)
        """
        batch_size, channels, _, _ = padded_inputs.shape
        k = self.kernel_size
        stride = self.stride
        out_spatial = out_height * out_width

        # Row ordering matches:
        cols = np.empty((batch_size, channels * k * k, out_spatial), dtype=padded_inputs.dtype)
        for y in range(k):
            y_max = y + stride * out_height
            for x in range(k):
                x_max = x + stride * out_width
                patch = padded_inputs[:, :, y:y_max:stride, x:x_max:stride]  # (N, C, out_h, out_w)
                patch = patch.reshape(batch_size, channels, out_spatial)
                row_block = (y * k + x) * channels
                cols[:, row_block:row_block + channels, :] = patch
        return cols

    def _col2im(self, dcols, out_height, out_width):
        """
        Inverse of _im2col for gradients.

        Args:
            dcols: (N, C * k * k, out_height * out_width)

        Returns:
            d_padded: (N, C, H_p, W_p)
        """
        batch_size, channels, pH, pW = self.padded_inputs.shape
        k = self.kernel_size
        stride = self.stride
        out_spatial = out_height * out_width
        if dcols.shape[-1] != out_spatial:
            raise ValueError("dcols has wrongs spatial dimension")

        d_padded = np.zeros_like(self.padded_inputs)
        for y in range(k):
            y_max = y + stride * out_height
            for x in range(k):
                x_max = x + stride * out_width
                row_block = (y * k + x) * channels
                patch_grad = dcols[:, row_block:row_block + channels, :]  # (N, C, out_h*out_w)
                patch_grad = patch_grad.reshape(batch_size, channels, out_height, out_width)
                d_padded[:, :, y:y_max:stride, x:x_max:stride] += patch_grad
        return d_padded

    def forward(self, inputs):
        """
        Forward pass for a convolutional layer.
        """
        self.inputs = inputs
        if inputs.ndim == 3:
            # Single sample, add batch dim
            self.input_was_single = True
            inputs = inputs[None, ...]
        else:
            self.input_was_single = False

        batch_size, channels, in_height, in_width = inputs.shape
        if channels != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {channels}")

        if self.padding > 0:
            padded = np.pad(
                inputs,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode="constant",
                constant_values=0.0,
            )
        else:
            padded = inputs

        self.padded_inputs = padded
        _, _, pH, pW = padded.shape
        out_height = (pH - self.kernel_size) // self.stride + 1
        out_width = (pW - self.kernel_size) // self.stride + 1

        # Vectorized convolution via im2col.
        cols = self._im2col(padded, out_height, out_width)  # (N, C*k*k, out_h*out_w)
        self.cols = cols
        self.out_height = out_height
        self.out_width = out_width

        # Flatten weights to match cols ordering: (out_ch, k, k, in_ch) -> (out_ch, k*k*in_ch)
        w_flat = self.weights.transpose(0, 2, 3, 1).reshape(self.out_channels, -1)

        out_spatial = out_height * out_width
        # (out_ch, k*k*in_ch) x (N, k*k*in_ch, out_spatial) => (N, out_ch, out_spatial)
        output_flat = np.einsum("fk,nkp->nfp", w_flat, cols)
        output_flat += self.biases[None, :, None]
        output = output_flat.reshape(batch_size, self.out_channels, out_height, out_width)

        return output[0] if self.input_was_single else output

    def backward(self, output_grad):
        """
        Backward pass for the convolutional layer. Computes gradients and updates weights.
        """
        if self.input_was_single:
            output_grad = output_grad[None, ...]

        padded = self.padded_inputs
        batch_size, channels, pH, pW = padded.shape
        _, _, out_height, out_width = output_grad.shape
        out_spatial = out_height * out_width

        dout = output_grad.reshape(batch_size, self.out_channels, out_spatial)  # (N, out_ch, P)

        # Keep a copy for input gradient computation before updating weights.
        w_flat = self.weights.transpose(0, 2, 3, 1).reshape(self.out_channels, -1)

        # dW_flat[f,k] = sum_n sum_p dout[n,f,p] * cols[n,k,p]
        weight_grad_flat = np.einsum("nfp,nkp->fk", dout, self.cols)

        # Reshape back to (out_ch, in_ch, k, k)
        weight_grad = weight_grad_flat.reshape(self.out_channels, self.kernel_size, self.kernel_size, self.in_channels)
        weight_grad = weight_grad.transpose(0, 3, 1, 2)

        bias_grad = np.sum(output_grad, axis=(0, 2, 3))

        # Gradient wrt input cols: dcols[n,k,p] = sum_f w_flat[f,k] * dout[n,f,p]
        dcols = np.einsum("fk,nfp->nkp", w_flat, dout)
        padded_input_grad = self._col2im(dcols, out_height, out_width)

        self.weights -= self.lr * weight_grad
        self.biases -= self.lr * bias_grad

        if self.padding > 0:
            input_grad = padded_input_grad[:, :, self.padding:-self.padding, self.padding:-self.padding]
        else:
            input_grad = padded_input_grad

        return input_grad[0] if self.input_was_single else input_grad
    
class MaxPool(Layer):
    def __init__(self, pool_size, stride=None, padding=0, debug=False):
        super().__init__()
        self.pool_size = pool_size
        self.stride = stride if stride is not None else pool_size
        self.padding = padding
        self.debug = debug
        self.input_was_single = False

    def forward(self, inputs):
        """
        Forward pass for 2D max pooling layer.
        """
        self.inputs = inputs
        if inputs.ndim == 3:
            inputs = inputs[None, ...]
            self.input_was_single = True
        else:
            self.input_was_single = False

        if self.padding > 0:
            padded = np.pad(
                inputs,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode="constant",
                constant_values=-np.inf,
            )
        else:
            padded = inputs

        self.padded_inputs = padded
        batch_size, channels, in_height, in_width = padded.shape
        pool_size = self.pool_size
        stride = self.stride
        out_height = (in_height - pool_size) // stride + 1
        out_width = (in_width - pool_size) // stride + 1
        output = np.zeros((batch_size, channels, out_height, out_width))
        self.max_pos = np.zeros((batch_size, channels, out_height, out_width, 2), dtype=np.int32)
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        h_start = i * stride
                        h_end = h_start + pool_size
                        w_start = j * stride
                        w_end = w_start + pool_size
                        window = padded[b, c, h_start:h_end, w_start:w_end]
                        max_idx = np.argmax(window)
                        max_h = h_start + (max_idx // pool_size)
                        max_w = w_start + (max_idx % pool_size)
                        output[b, c, i, j] = padded[b, c, max_h, max_w]
                        self.max_pos[b, c, i, j, 0] = max_h
                        self.max_pos[b, c, i, j, 1] = max_w

        return output[0] if self.input_was_single else output

    def backward(self, output_grad):
        """
        Backward pass for max pooling layer.
        """
        if self.input_was_single:
            output_grad = output_grad[None, ...]

        padded = self.padded_inputs
        batch_size, channels, in_height, in_width = padded.shape
        _, _, out_height, out_width = output_grad.shape

        grad_padded = np.zeros_like(padded)
        for b in range(batch_size):
            for c in range(channels):
                for i in range(out_height):
                    for j in range(out_width):
                        grad = output_grad[b, c, i, j]
                        max_h, max_w = self.max_pos[b, c, i, j]
                        grad_padded[b, c, max_h, max_w] += grad

        if self.padding > 0:
            grad_input = grad_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        else:
            grad_input = grad_padded

        return grad_input[0] if self.input_was_single else grad_input
    
class Dropout(Layer):
    def __init__(self, rate):
        """
        Dropout layer to randomly set a fraction of inputs to zero during training. Helps prevent overfitting.
        """
        super().__init__()
        self.rate = rate
        self.mask = None
        self.training = True

    def forward(self, inputs):
        """
        Applies dropout to the inputs during training.
        """
        if (not self.training) or self.rate <= 0:
            self.mask = None
            return inputs

        keep_prob = 1.0 - self.rate
        self.mask = (np.random.rand(*inputs.shape) < keep_prob) / keep_prob
        return inputs * self.mask

    def backward(self, output_grad):
        """
        Backward pass for dropout.
        """
        return output_grad * self.mask if self.mask is not None else output_grad


