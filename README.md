# Neural Network Foundations & MNIST Digit Recognizer

Deep Learning Week 1 coursework using Python, PyTorch and Keras 3. The project includes a scratch perceptron, tensor exercises, a numerical pattern predictor and a live drawing interface for a trained MNIST classifier.

## Windows setup

Install Python 3.13 and Git. Open PowerShell in the project folder and run

```powershell
git clone https://github.com/MayNotBeHasan/MNIST-Digit-Recognizer-Keras-PyTorch.git
Set-Location MNIST-Digit-Recognizer-Keras-PyTorch
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The project uses Keras 3 with the PyTorch backend. No TensorFlow installation or paid API is required. The saved models are included. Repeating the MNIST experiments downloads the official dataset to `.cache`.

## Run the digit recognizer

```powershell
.\.venv\Scripts\python.exe -m deep_learning_lab.digit_app
```

Open **http://127.0.0.1:8000**. Draw a digit in the canvas and lift the pointer. The page displays the predicted digit and class probabilities. Clear the canvas to try again. Stop the server with Ctrl+C.

The [browser test screenshot](artifacts/canvas-demo.png) shows an actual drawing and prediction.

## Open the notebooks

```powershell
.\.venv\Scripts\python.exe -m notebook
```

Open `notebooks/01-Neural-Network-Foundations.ipynb` for the perceptron, tensor operations and PyTorch regression. Open `notebooks/02-Keras-MNIST-Experiments.ipynb` for the architecture, recorded 50-epoch comparisons and predictions. Select the virtual environment's Python kernel.

The notebooks include executed outputs. The second notebook can repeat training by setting `TRAIN_ALL = True`. This overwrites the saved models and history.

## Reproduce experiments

```powershell
.\.venv\Scripts\python.exe -m scripts.run_regression
.\.venv\Scripts\python.exe -m deep_learning_lab.mnist
.\.venv\Scripts\python.exe -m scripts.plot_mnist
.\.venv\Scripts\python.exe -m scripts.evaluate_digit_demo
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Training all three models takes CPU time. The official MNIST training set is split into 55,000 training and 5,000 validation examples using seed 42. The 10,000-example test set remains separate. All three models use the same architecture, optimizer and training schedule.

## Recorded results

| Hidden activation | Test accuracy | Test loss |
| --- | ---: | ---: |
| ReLU | 97.89% | 0.11369 |
| Sigmoid | 97.95% | 0.07210 |
| Tanh | 97.99% | 0.08891 |

See the [50-epoch curves](artifacts/mnist-learning-curves.png), [test predictions](artifacts/mnist-predictions.png) and [confusion matrix](artifacts/mnist-confusion.png). The [regression graph](artifacts/regression-results.png) compares the two learning rates and plots actual versus predicted outputs.

These are results from one seed. The drawing interface uses the ReLU model, chosen before comparing test scores. Hand-drawn inputs can differ substantially from MNIST.

## Project structure

```text
deep_learning_lab/   Perceptron, PyTorch regression, Keras training and web app
notebooks/           Executed coursework notebooks
scripts/             Experiment, plotting and evaluation scripts
artifacts/           Saved models, histories, plots and browser test
docs/                Written assignment explanations
tests/               Automated tests
```

## Dataset

MNIST is loaded from the [Keras dataset host](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). The loader checks the file's SHA-256 checksum. See the [MNIST project page](https://yann.lecun.com/exdb/mnist/) for dataset background.
