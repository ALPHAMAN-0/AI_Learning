# 7.4 Long Short-Term Memory (LSTM)

> **In one line:** A **Long Short-Term Memory (LSTM)** network is an RNN with an extra **cell state** and three **gates** (forget, input and output) that decide what to erase, what to store and what to pass on.

## Simple idea

You carry a notebook through a long lecture. At each new slide you erase lines that no longer matter (forget gate), write down new key points (input gate), and read out only the part you need right now (output gate). The notebook lasts the whole lecture, so points from the start survive to the end.

## Key points

- Built to fix the RNN's short memory (vanishing gradient, 7.3) and learn **long-term dependencies**.
- Two states pass from step to step: the **cell state C_t** (long-term memory) and the **hidden state h_t** (short-term output).
- Each gate is a sigmoid layer. It outputs numbers between 0 (block) and 1 (let through), which multiply the information element by element.
- An LSTM layer has 4 weight blocks (3 gates and the candidate), so it has about 4 times the parameters of a simple RNN of the same size.
- Uses: translation, speech recognition, text generation ([Chapter 11](../11-Text-Generation-Summarization-and-QA/README.md), 11.4), time series, anomaly detection.

## Equations

```text
f_t  = sigmoid(W_f x [h_(t-1), x_t] + b_f)        forget gate
i_t  = sigmoid(W_i x [h_(t-1), x_t] + b_i)        input gate
C~_t = tanh(W_c x [h_(t-1), x_t] + b_c)           candidate memory
C_t  = f_t * C_(t-1) + i_t * C~_t                 new cell state
o_t  = sigmoid(W_o x [h_(t-1), x_t] + b_o)        output gate
h_t  = o_t * tanh(C_t)                            new hidden state
```

[h_(t-1), x_t] = the previous hidden state and the current input joined into one vector, W and b = weights and bias of each gate, x = matrix multiply, * = element-wise multiply, C~_t = new values that could be added to memory.

## Worked example (one memory cell)

Old memory C_(t-1) = 2.0. The gates give f = 0.9, i = 0.5, C~ = 0.8, o = 0.6.

```text
C_t = 0.9 x 2.0 + 0.5 x 0.8 = 1.8 + 0.4 = 2.2
h_t = 0.6 x tanh(2.2) = 0.6 x 0.976 = 0.586
```

Most of the old memory survives (f = 0.9) and a little new information is added.

## Why it fixes vanishing gradients

In a simple RNN, the memory is pushed through tanh and multiplied by W_hh at every step, so the gradient shrinks step after step. In an LSTM, the cell state changes by **addition**: C_t = f_t * C_(t-1) + new part. Along this path the gradient is multiplied only by f_t. When the network learns f_t close to 1, the gradient travels back through many steps almost unchanged. This greatly reduces the problem, though very long texts are still hard.

## Code (Keras 3)

```python
import keras
from keras import layers

model = keras.Sequential([
    keras.Input(shape=(None,), dtype="int32"),         # word ids
    layers.Embedding(input_dim=10000, output_dim=64),
    layers.Bidirectional(layers.LSTM(64)),   # reads left to right and right to left
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

`LSTM(64, return_state=True)` also returns the final h and C. Seq2Seq encoders use them (7.6). Keras starts the forget-gate bias at 1 (`unit_forget_bias=True`), so early in training the cell keeps its memory by default.

## Remember for exams

- Three gates (forget, input, output) and two states (C_t long-term, h_t short-term).
- Gates use sigmoid (0 to 1). The candidate C~_t and the squashed memory tanh(C_t) use tanh (-1 to 1).
- The additive cell-state update is what keeps the gradient alive.

---

Source: [Introduction to Long Short Term Memory](https://www.geeksforgeeks.org/deep-learning/deep-learning-introduction-to-long-short-term-memory/)

Previous: [7.3 Recurrent Neural Networks (RNN)](03-recurrent-neural-networks.md) | [Chapter 7 home](README.md) | Next: [7.5 Gated Recurrent Unit (GRU)](05-gru.md)
