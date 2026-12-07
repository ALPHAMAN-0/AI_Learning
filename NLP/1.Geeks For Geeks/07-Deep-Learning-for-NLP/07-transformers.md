# 7.7 The Transformer

> **In one line:** The **Transformer** is a neural network built on **self-attention** instead of recurrence: it looks at all the words of a sentence at once and learns which words matter to each other.

## Simple idea

In a group discussion, everyone hears everyone at the same time and decides whose words matter most for their own point. An RNN is more like passing a note down a line of people, one at a time, while the message fades.

## Key points

- Why: RNNs read one word at a time (slow) and forget far words. Seq2Seq squeezes the input into one vector (7.6). Self-attention links any two words directly: in "XYZ went to France ... and met the president of that country", *that country* attends straight to *France*.
- Each word's vector depends on its context, so *point* in "a sharp point" and in "point at people" gets two different vectors.
- **Multi-head attention**: several attention heads run side by side, each with its own Q, K and V weights, so each can catch a different relation. Their outputs are joined and mixed.
- **Positional encoding**: attention has no sense of word order, so a position vector is added to each word embedding. The original model builds it from sine and cosine waves. Many later models (such as BERT) learn it instead.
- Each layer also has a **feed-forward network**, FFN(v) = ReLU(v x W1 + b1) x W2 + b2, applied to each word vector v, and **Add & Norm** (residual connection + layer normalization) after every sub-layer.
- Limits: needs much compute and data. Attention compares every pair of words, so cost grows with the square of the text length, and input length is capped.

## Self-attention

```text
Attention(Q, K, V) = softmax(Q x K^T / sqrt(d_k)) x V
```

Each word's embedding is multiplied by three learned matrices. **Query (Q)** = what this word is looking for. **Key (K)** = what it offers, matched against queries. **Value (V)** = the information it passes on. K^T = K transposed, so Q x K^T scores every pair of words. d_k = length of a key vector: dividing by sqrt(d_k) keeps scores small, so softmax does not get too sharp. Softmax turns each row of scores into weights that add up to 1, and each output is the weighted sum of the values.

**Example** (3 words, d_k = 2): word 1 has query [1, 0]. Keys: [1, 0], [0, 1], [1, 1]. Values: [1, 0], [0, 1], [0.5, 0.5].

```text
scores  = [1, 0, 1] / sqrt(2)  = [0.707, 0, 0.707]
weights = softmax(scores)      = [0.401, 0.198, 0.401]
output  = 0.401 x [1, 0] + 0.198 x [0, 1] + 0.401 x [0.5, 0.5] = [0.602, 0.398]
```

Word 1 attends mostly to words 1 and 3, whose keys match its query.

## Encoder and decoder stacks

- **Encoder layer**: self-attention (every word sees every word), then the feed-forward network. The original model stacks 6 encoder layers and 6 decoder layers.
- **Decoder layer**: **masked** self-attention (a word sees only earlier words, so text comes out left to right), then **encoder-decoder attention** (queries from the decoder, keys and values from the encoder), then the feed-forward network. A linear layer and softmax give next-word probabilities.

| Family | Built from | Good for | Examples ([Chapter 8](../08-Pre-Trained-Language-Models/README.md)) |
|---|---|---|---|
| **Encoder-only** | encoder stack, sees both sides | understanding: classification, NER | BERT, RoBERTa, DistilBERT |
| **Decoder-only** | masked decoder stack | generating text | GPT |
| **Encoder-decoder** | both stacks | text to text: translation, summaries | T5, BART |

## Why it parallelizes better than RNNs

An RNN cannot start word t + 1 before word t, because h_t needs h_(t-1). Self-attention handles all positions in a few big matrix multiplications at once, which GPUs do fast, so training is much quicker. Generating text is still one token at a time, as GfG notes for GPT.

## Code: one encoder block (Keras 3)

```python
import keras
from keras import layers

inputs = keras.Input(shape=(None, 64))             # word embeddings + positions
attn = layers.MultiHeadAttention(num_heads=4, key_dim=16)(inputs, inputs)  # self-attention
x = layers.LayerNormalization()(inputs + attn)     # Add & Norm
ffn = layers.Dense(128, activation="relu")(x)
ffn = layers.Dense(64)(ffn)                        # feed-forward network
outputs = layers.LayerNormalization()(x + ffn)     # Add & Norm
encoder_block = keras.Model(inputs, outputs)
```

The same tensor as query and value makes it self-attention. In a decoder, add `use_causal_mask=True` to the attention call to hide future words. Translation with ready-made Transformers is in [Chapter 10](../10-Information-Extraction-and-Machine-Translation/README.md) (10.5).

## Remember for exams

- Attention(Q, K, V) = softmax(Q x K^T / sqrt(d_k)) x V. Dividing by sqrt(d_k) keeps softmax from saturating.
- Positional encoding is needed because attention ignores word order.
- Encoder-only = BERT (understanding), decoder-only = GPT (generation), encoder-decoder = T5 (text to text).

---

Source: [Transformers in Machine Learning](https://www.geeksforgeeks.org/machine-learning/getting-started-with-transformers/)

Previous: [7.6 Seq2Seq Models](06-seq2seq.md) | [Chapter 7 home](README.md) | Next: [7.8 Summary and Practice](08-summary-and-practice.md)
