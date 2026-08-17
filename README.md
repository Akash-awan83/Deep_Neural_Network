# Neural Networks from Scratch (NumPy)

A fully-connected deep neural network implemented from first principles in NumPy — no PyTorch, no TensorFlow — to build a real understanding of forward propagation, backpropagation, and gradient-based optimization, following the AE Studio / DataLab "Neural Networks from Scratch" tutorial structure and extended into a working, trainable network.

## Why

Frameworks like PyTorch make it easy to build a network without ever touching the actual math. This project goes the other way: every matrix multiplication, every derivative, and every weight update is written and derived by hand, to build first-principles intuition for how a network actually learns.

## Architecture

A 3-layer network: input layer → 1 hidden layer → output layer, fully connected.

- **Input layer:** 784 nodes (a flattened 28×28 MNIST digit image)
- **Hidden layer:** 64 nodes, with a configurable activation (sigmoid or ReLU)
- **Output layer:** 10 nodes (digit classes 0–9), with softmax

## Repository Contents

| File | Purpose |
|---|---|
| `dnn.py` | The `DNN` class: weight initialization (5 schemes), forward pass, backpropagation, cross-entropy loss, and an SGD / SGD-with-Momentum optimizer. |
| `mnist_loader.py` | Loads MNIST from OpenML, normalizes pixel values, one-hot encodes labels, and produces shuffled train/test splits ready to feed into `DNN`. |

## What's Implemented

- **Weight initialization:** scaled-normal, Xavier (normal & uniform), and He (normal & uniform) — selectable per model.
- **Activations:** sigmoid and ReLU, each with their forward and derivative implementations, plus softmax on the output layer.
- **Forward pass:** `Z1 = W1ᵀX + b1 → A1 = f(Z1) → Z2 = W2ᵀA1 + b2 → A2 = softmax(Z2)`.
- **Backpropagation:** manually derived gradients for `W1, b1, W2, b2` from cross-entropy loss through both layers.
- **Optimizers:** plain SGD, and SGD with Momentum (`v ← βv + (1-β)∇L`, `θ ← θ - ηv`).
- **Training loop:** mini-batch training with per-epoch shuffling and train/test accuracy + loss reporting.

## How to Run

```bash
pip install numpy scikit-learn
python -c "
from mnist_loader import x_train, y_train, x_test, y_test
from dnn import DNN

net = DNN(sizes=[784, 64, 10], activation='sigmoid', weight_init='xavier_normal')
net.train(x_train, y_train, x_test, y_test, epochs=10, batch_size=64, optimizer='momentum', l_rate=0.5)
"
```

`mnist_loader.py` downloads MNIST from OpenML on first run (~70,000 images), which can take a few minutes depending on connection.

## Notes on Debugging

This implementation went through a real debugging pass — the version below reflects fixes for issues that came up while getting it running, kept here as a note for anyone building their own version from scratch:

- Matrix shapes have to be tracked carefully through both the forward and backward pass — a transpose in the wrong place fails silently if two layer sizes happen to match, and only shows up as wrong shapes (or wrong answers) later.
- `fetch_openml` returns a DataFrame by default; indexing it with a shuffled integer array does not do what you'd expect (it tries to match column labels, not row positions) unless you pull out the underlying NumPy array first.
- The auxiliary `one_hot` encoding function needs to exist before it's called — an easy thing to reference from a tutorial snippet without actually including its definition.
- Cross-entropy loss needs a small epsilon inside the `log()` to avoid blowing up when the model is confidently wrong early in training.

## Limitations & Future Work

- Only one hidden layer is supported; extending `sizes` to support arbitrary depth would make this more general.
- No learning-rate scheduling or early stopping.
- No convolutional layers, so this treats each image as a flat 784-length vector rather than exploiting 2D spatial structure — a natural next step after this.
