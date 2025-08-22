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

class MeanAbsoluteError(CostFunction):
    @staticmethod
    def cost(y_hat, y):
        return np.mean(np.abs(y_hat - y))

    @staticmethod
    def grad(y_hat, y):
        return np.where(y_hat > y, 1, -1) / y_hat.size
