# Neural Network Foundations and PyTorch

## Core concepts

A neuron computes a weighted sum of its inputs plus a bias. Weights control the contribution of each input. The bias shifts the sum. An activation function transforms the result and can introduce nonlinearity.

An epoch is a pass through the training data. A batch is the group of examples used for one update. The learning rate controls the size of an optimizer's parameter update. A large rate can make training unstable. A small rate can slow convergence.

Forward propagation computes predictions. A loss function measures their error. Backpropagation uses the chain rule to compute gradients. An optimizer updates parameters using those gradients.

## Tensor exercise

The first notebook creates a vector with 12 values, reshapes it to a 3 by 4 matrix, multiplies it by a 4 by 1 weight tensor, and indexes an individual value. Matrix dimensions must agree for multiplication.

## Synthetic regression

The data follows y = 2.5x - 1 plus seeded Gaussian noise. A linear PyTorch model is trained with SGD and mean squared error for 100 epochs. The split contains 420 training, 90 validation and 90 test examples.

| Learning rate | Test MSE | Learned weight | Learned bias |
| --- | ---: | ---: | ---: |
| 0.01 | 0.03891 | 2.500 | -0.996 |
| 0.10 | 0.03881 | 2.489 | -1.002 |

Both rates recovered a relationship close to the generating equation. The larger rate moves more quickly at first. The held-out error remains above zero because the targets include noise. See the [loss and actual-versus-predicted graph](../artifacts/regression-results.png).

## Perceptron and activations

The scratch perceptron updates weights after a mistaken binary prediction. It learns AND and OR, which are linearly separable. XOR requires a nonlinear representation. The universal approximation theorem states that sufficiently wide networks with suitable activations can approximate continuous functions on compact domains. It gives no guarantee about the outcome of training.

ReLU returns max(0, x). Sigmoid maps values to the interval from 0 to 1. Tanh maps values to the interval from -1 to 1. Sigmoid and tanh can have small gradients in their saturated regions.

## Tools

PyTorch supplies tensors, automatic differentiation and the regression optimizer. Keras provides the dense classification model and training loop. This project uses Keras 3 with the PyTorch backend. TensorFlow is another framework and a supported Keras backend, but it was not installed or tested here.

## MNIST experiment

The three Dense layers have 128, 64 and 10 units. The hidden activation changes between ReLU, sigmoid and tanh. The final layer uses softmax. All runs use Adam, a learning rate of 0.001, batch size 512, 50 epochs and seed 42.

| Activation | Final validation accuracy | Test accuracy | Test loss |
| --- | ---: | ---: | ---: |
| ReLU | 97.80% | 97.89% | 0.11369 |
| Sigmoid | 97.86% | 97.95% | 0.07210 |
| Tanh | 97.66% | 97.99% | 0.08891 |

The training and validation curves diverge as the models fit the training data. Tanh has the highest test accuracy in this single run, while sigmoid has the lowest test loss. Small differences do not establish a general ranking. The drawing app uses the preselected ReLU model.

## Mini projects

The Numerical Pattern Predictor learns a continuous relationship from synthetic data. The MNIST Digit Recognizer accepts a drawing, centers it in a 28 by 28 image and predicts a digit. Its probabilities can be unreliable for drawings that differ from MNIST.
