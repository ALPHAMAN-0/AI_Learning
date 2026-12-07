# 7.5 Gated Recurrent Unit (GRU)

> **In one line:** A **gated recurrent unit (GRU)** is a simpler LSTM with two gates, **update** and **reset**, and no separate cell state.

## Simple idea

The LSTM notebook has three rules. The GRU uses one dial and one switch instead. The dial (update gate) sets how much of the old note to keep and how much of the new draft to take. The switch (reset gate) sets how much of the old note to look at while writing the draft.

## Key points

- Introduced by Cho et al. in 2014.
- **Update gate z_t**: balances keeping the old hidden state against taking the new candidate. It does the job of the LSTM's forget and input gates together.
- **Reset gate r_t**: how much of the old state is used to build the candidate. r near 0 means "start fresh".
- Only a hidden state h_t, which is also the memory. No cell state and no output gate.
- 3 weight blocks instead of 4, so about 25% fewer parameters than an LSTM. It trains faster and often reaches similar accuracy.
- Like the LSTM, its gated, mostly additive update helps stop gradients from vanishing.

## Equations

```text
r_t  = sigmoid(W_r x [h_(t-1), x_t] + b_r)          reset gate
z_t  = sigmoid(W_z x [h_(t-1), x_t] + b_z)          update gate
h~_t = tanh(W_h x [r_t * h_(t-1), x_t] + b_h)       candidate state
h_t  = (1 - z_t) * h_(t-1) + z_t * h~_t             new hidden state
```

[a, b] = two vectors joined, x = matrix multiply, * = element-wise multiply, h~_t = candidate hidden state, W and b = weights and biases.

Example: h_(t-1) = 0.9, h~_t = -0.5, z_t = 0.3 gives h_t = 0.7 x 0.9 + 0.3 x (-0.5) = 0.63 - 0.15 = **0.48**.

Note: Keras writes the last line the other way round, h_t = z_t * h_(t-1) + (1 - z_t) * h~_t. The idea is the same. Only the meaning of z flips, from "how much to update" to "how much to keep".

## RNN vs LSTM vs GRU

| Feature | Simple RNN | LSTM | GRU |
|---|---|---|---|
| Gates | none | 3 (forget, input, output) | 2 (update, reset) |
| States | h_t | h_t and cell C_t | h_t |
| Weight blocks | 1 | 4 | 3 |
| Parameters (input 100, 64 units) | 10,560 | 42,240 | 31,680 (Keras: 31,872) |
| Long-term memory | poor | best | good |
| Speed | fastest | slowest | in between |
| Pick it when | short sequences, learning | long texts, best accuracy | less data or compute |

Parameters = blocks x (units x (input + units) + units). For the simple RNN: 64 x (100 + 64) + 64 = 10,560. The Keras GRU default `reset_after=True` adds a second bias per block: 3 x (64 x 164 + 2 x 64) = 31,872.

## Code (Keras 3)

```python
import keras
from keras import layers

model = keras.Sequential([
    keras.Input(shape=(None,), dtype="int32"),         # word ids
    layers.Embedding(input_dim=10000, output_dim=64),
    layers.GRU(64, return_sequences=True),   # passes every h_t to the next layer
    layers.GRU(64),                          # keeps only the last h_t
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

GfG stacks two GRU layers the same way, but to forecast tomorrow's temperature from the last 100 days (a time series).

**Update:** GfG writes `GRU(units=50, return_sequences=True, input_shape=(X.shape[1], 1))`. In Keras 3, put `keras.Input(shape=(X.shape[1], 1))` first instead of passing `input_shape` to the layer.

## Remember for exams

- GRU: 2 gates and no cell state. LSTM: 3 gates and a cell state.
- The update gate works like the LSTM's forget and input gates combined.
- GRU is lighter and faster. LSTM is often slightly better on very long dependencies.

---

Source: [Gated Recurrent Unit Networks](https://www.geeksforgeeks.org/machine-learning/gated-recurrent-unit-networks/)

Previous: [7.4 Long Short-Term Memory (LSTM)](04-lstm.md) | [Chapter 7 home](README.md) | Next: [7.6 Seq2Seq Models](06-seq2seq.md)
