import numpy as np

class CostFunction:
    """
    Base class for cost functions in the neural networks.
    """

    @staticmethod
    def cost(y_hat, y):
        """
        Calculates the loss value given predictions and true labels.
        """
        raise NotImplementedError

    @staticmethod
    def grad(y_hat, y):
        """
        Computes the gradient of the loss with respect to the predictions.
        """
        raise NotImplementedError

# Mean Square Error
class MeanSquare(CostFunction):
    @staticmethod
    def cost(y_hat, y):
        return np.mean((y_hat - y) ** 2)

    @staticmethod
    def grad(y_hat, y):
        return 2 * (y_hat - y) / y_hat.size

# Cross-Entropy
class CrossEntropy(CostFunction):
    @staticmethod
    def cost(y_hat, y):
        num_classes = y_hat.shape[1]
        y_one_hot = np.eye(num_classes)[y]
        return -np.mean(np.sum(y_one_hot * np.log(y_hat + 1e-9), axis=1))

    @staticmethod
    def grad(y_hat, y):
        num_classes = y_hat.shape[1]
        y_one_hot = np.eye(num_classes)[y]
        return (y_hat - y_one_hot) / y_hat.shape[0]

class CrossEntropyWithLogits(CostFunction):
    """
    Cross-entropy loss that takes logits
    Linear -> logits, then CE-with-logits.
    """
    @staticmethod
    def _log_softmax(logits):
        # Stable log-softmax
        z = logits - np.max(logits, axis=1, keepdims=True)
        logsumexp = np.log(np.sum(np.exp(z), axis=1, keepdims=True) + 1e-12)
        return z - logsumexp

    @staticmethod
    def cost(logits, y):
        log_probs = CrossEntropyWithLogits._log_softmax(logits)
        return -np.mean(log_probs[np.arange(logits.shape[0]), y])

    @staticmethod
    def grad(logits, y):
        # dL/dlogits = (softmax(logits) - y_one_hot) / batch
        z = logits - np.max(logits, axis=1, keepdims=True)
        exp_z = np.exp(z)
        probs = exp_z / (np.sum(exp_z, axis=1, keepdims=True) + 1e-12)
        probs[np.arange(logits.shape[0]), y] -= 1.0
        return probs / logits.shape[0]

class MeanAbsoluteError(CostFunction):
    @staticmethod
    def cost(y_hat, y):
        return np.mean(np.abs(y_hat - y))

    @staticmethod
    def grad(y_hat, y):
        return np.where(y_hat > y, 1, -1) / y_hat.size
