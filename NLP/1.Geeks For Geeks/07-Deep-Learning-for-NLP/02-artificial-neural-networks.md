# 7.2 Artificial Neural Networks (ANN)

> **In one line:** An **artificial neural network (ANN)** is a set of layers of small units (**neurons**). Each neuron takes a weighted sum of its inputs plus a bias, passes it through an **activation function**, and learns its weights from data.

## Simple idea

Picture rows of judges. The first row looks at the words and gives scores, the next row combines those scores, and the last row gives the verdict. After each wrong verdict, every judge changes a little how much they trust each input. After many rounds, the verdicts get good.

## Key points

- **Neuron**: z = w1 x x1 + ... + wn x xn + b, then output a = f(z). **Weights** set how much each input matters, the **bias** shifts the result, and the **activation f** adds non-linearity. Without it, many layers collapse into one linear model.
- **Layers**: **input** (the features, such as a multi-hot word vector), **hidden** (learn patterns), **output** (the prediction). Many hidden layers make a **deep** network.
- History: the **McCulloch-Pitts** neuron (1943) outputs 1 if the weighted sum reaches a threshold, else 0. It can only solve linearly separable problems.
- **Forward pass**: data flows from input through hidden layers to output.
- **Loss**: how wrong the output is. Mean squared error for numbers, **cross-entropy** for classes.
- **Backpropagation**: the chain rule finds each weight's **gradient** (how the loss changes when that weight changes), from the output layer back to the input.
- **Gradient descent**: w = w - α x (dLoss / dw), with **learning rate** α. One pass over all training data is an **epoch**. Variants: SGD, RMSprop, **Adam** (adapts the rate for each weight).
- Good: handles noisy data, fast once trained. Bad: needs much data and compute, can overfit.

## Activation functions

| Function | Formula | Range | Typical use | f(-2), f(0), f(2) |
|---|---|---|---|---|
| Sigmoid | 1 / (1 + e^(-z)) | 0 to 1 | binary output | 0.119, 0.5, 0.881 |
| Tanh | (e^z - e^(-z)) / (e^z + e^(-z)) | -1 to 1 | hidden layers, RNNs | -0.964, 0, 0.964 |
| ReLU | max(0, z) | 0 and up | hidden layers | 0, 0, 2 |
| Softmax | e^(z_i) / sum of all e^(z_j) | 0 to 1, sums to 1 | multi-class output | [2, 1, 0.1] gives [0.659, 0.242, 0.099] |

**Leaky ReLU** lets a small slope through for negative z, so neurons do not "die". ReLU also eases the vanishing gradient problem (7.3).

## Worked example: one neuron learns

Words [good, bad, movie]. "good movie" gives x = [1, 0, 1]. Weights w = [0.8, -0.6, 0.1], bias b = -0.2, sigmoid output, true label y = 1.

```text
forward:   z = 0.8 x 1 + (-0.6) x 0 + 0.1 x 1 - 0.2 = 0.7
           a = sigmoid(0.7) = 0.668
loss:      -log(0.668) = 0.403
gradient:  dLoss/dw_i = (a - y) x x_i = -0.332 x x_i
update:    α = 0.5:  w_good = 0.8 - 0.5 x (-0.332) = 0.966,  w_movie = 0.1 + 0.166 = 0.266
again:     a = sigmoid(0.966 + 0.266 - 0.2) = sigmoid(1.032) = 0.737   (closer to 1)
```

The bias is kept fixed here to keep the numbers short. w_bad does not change, because its input was 0.

## Code (Keras 3)

```python
import numpy as np
import keras
from keras import layers

texts = np.array(["I love this movie", "a great film", "I hate this movie", "a boring film"])
y = np.array([1, 1, 0, 0])
vectorize = layers.TextVectorization(output_mode="multi_hot")   # 1 if the word is present
vectorize.adapt(texts)
X = vectorize(texts)

model = keras.Sequential([
    keras.Input(shape=(X.shape[1],)),
    layers.Dense(16, activation="relu"),       # hidden layer
    layers.Dense(1, activation="sigmoid"),     # P(positive)
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X, y, epochs=20, verbose=0)
```

`model.predict(vectorize(["a great movie"]))` then gives a probability between 0 and 1. The exact value changes from run to run, because the weights start random.

## Remember for exams

- Neuron = weighted sum + bias + activation. Without a non-linear activation, stacked layers are no better than one linear layer.
- Backpropagation computes the gradients. Gradient descent uses them to update the weights.
- Sigmoid for a binary output, softmax for multi-class, ReLU in hidden layers.

---

Source: [Introduction to Artificial Neural Networks and its Applications](https://www.geeksforgeeks.org/deep-learning/artificial-neural-networks-and-its-applications/)

Previous: [7.1 NLP with Deep Learning: An Overview](01-nlp-with-deep-learning.md) | [Chapter 7 home](README.md) | Next: [7.3 Recurrent Neural Networks (RNN)](03-recurrent-neural-networks.md)
