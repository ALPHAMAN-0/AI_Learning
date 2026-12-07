# 7.3 Recurrent Neural Networks (RNN)

> **In one line:** A **recurrent neural network (RNN)** reads a sequence one step at a time and keeps a **hidden state**, a memory of everything it has read so far.

## Simple idea

When you read a sentence word by word, you do not forget the start when you reach the end. Your understanding after each word is the hidden state. The same brain (the same weights) reads every word.

## Key points

- A feed-forward network (7.2) sees each input alone. An RNN has a **loop** that passes the hidden state on to the next step.
- **Weights are shared** across time steps: the same W_xh, W_hh and b are used at every word, so one RNN handles sentences of any length.
- **Unrolling** draws the loop as a chain, one copy per time step. Training through this chain is **backpropagation through time (BPTT)**: the error flows back through every step.
- **Vanishing gradient**: going back in time, the gradient is multiplied by a factor at each step. If the factor is below 1, it fades (0.5^10 = 0.001), so early words stop affecting learning. **Exploding gradient**: a factor above 1 makes it blow up (1.5^10 = 57.7) and training becomes unstable.
- Variants: vanilla RNN, **bidirectional RNN** (reads both ways, good for NER when the whole sentence is known), LSTM (7.4) and GRU (7.5).
- Uses: language modelling, sentiment analysis, translation, speech recognition, time series.

## Formula

```text
h_t = tanh(W_hh x h_(t-1) + W_xh x x_t + b)
y_t = W_hy x h_t
```

x_t = input at step t (a word's embedding), h_t = hidden state at step t (h_0 is all zeros), h_(t-1) = the previous hidden state, W_xh = input-to-hidden weights, W_hh = hidden-to-hidden (recurrent) weights, W_hy = hidden-to-output weights, b = bias, y_t = output at step t (often passed through softmax).

## Worked example (one number per word)

W_xh = 0.5, W_hh = 0.8, b = 0, inputs x = [1, 0, 1]:

```text
h_1 = tanh(0.8 x 0     + 0.5 x 1) = tanh(0.500) = 0.462
h_2 = tanh(0.8 x 0.462 + 0.5 x 0) = tanh(0.370) = 0.354    <- the memory fades
h_3 = tanh(0.8 x 0.354 + 0.5 x 1) = tanh(0.783) = 0.654
```

## Types of RNN

| Type | Input to output | Example |
|---|---|---|
| One-to-one | 1 to 1 | plain classification, no sequence |
| One-to-many | 1 to a sequence | image captioning: one image in, a sentence out |
| Many-to-one | a sequence to 1 | sentiment analysis: a review in, one label out |
| Many-to-many | a sequence to a sequence | translation (lengths differ, 7.6), POS tagging or NER (one label per word) |

## Code (many-to-one, Keras 3)

```python
import keras
from keras import layers

model = keras.Sequential([
    keras.Input(shape=(None,), dtype="int32"),        # word ids from TextVectorization (7.1)
    layers.Embedding(input_dim=10000, output_dim=32),
    layers.SimpleRNN(32),                    # gives only the last h_t: many-to-one
    layers.Dense(1, activation="sigmoid"),   # positive or negative
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

`SimpleRNN(32, return_sequences=True)` gives h_t for every word instead: use it for many-to-many tagging or to stack RNN layers. Wrap a layer in `layers.Bidirectional(...)` to read both ways. Full RNN classifiers are in [Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md) (9.4, 9.8).

**Update:** GfG's character-level text generator writes `SimpleRNN(50, input_shape=(seq_length, len(chars)))`. Keras 3 warns against `input_shape` on a layer: start the model with `keras.Input(shape=(seq_length, len(chars)))` instead.

## Remember for exams

- Same weights at every time step. The hidden state is the memory.
- BPTT = backpropagation on the unrolled network.
- Vanishing gradients give RNNs a short memory, which LSTM and GRU largely fix. Exploding gradients are usually tamed by **gradient clipping**.
- Sentiment = many-to-one. Translation = many-to-many with an encoder-decoder.

---

Source: [Introduction to Recurrent Neural Networks](https://www.geeksforgeeks.org/machine-learning/introduction-to-recurrent-neural-network/)

Previous: [7.2 Artificial Neural Networks (ANN)](02-artificial-neural-networks.md) | [Chapter 7 home](README.md) | Next: [7.4 Long Short-Term Memory (LSTM)](04-lstm.md)
