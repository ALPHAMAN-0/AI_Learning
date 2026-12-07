# 11.5 Text Generation with FNet

> **In one line:** **FNet** (Fourier Network) is a Transformer whose encoder swaps **self-attention** for a plain **Fourier transform** that mixes the tokens, so it is faster and lighter at a small cost in accuracy.

## Simple idea

In a Transformer meeting, every person asks every other person "how relevant are you to me?" (attention). With n people that is n x n questions. In FNet, everyone speaks into one shared mixing desk that blends all voices in a fixed way (the Fourier transform). Each person still hears a bit of everyone, but nobody has to learn whom to listen to.

## Key points

- An FNet encoder block = **Fourier mixing** -> Add & LayerNorm -> feed-forward (Dense, ReLU, Dense) -> Add & LayerNorm. It is a Transformer encoder (7.7) with the attention sublayer replaced.
- Mixing: `y = Real( FFT_tokens( FFT_features(x) ) )`, a 2-D FFT over the sequence and the hidden dimension, keeping only the real part.
- The mixing step has **no learned weights**. The FFT costs about n log n for n tokens, while self-attention costs n^2. So FNet trains faster, uses less memory and handles long inputs more cheaply.
- Cost: somewhat lower accuracy, because the mixing cannot focus on particular word pairs. The FNet paper reports about 92 to 97% of BERT's accuracy on the GLUE benchmark. It is also harder to interpret (no attention map), with fewer tools and papers than BERT or GPT.
- Hugging Face has it as `FNetModel` (checkpoint `google/fnet-base`).

## How the mixing works (runnable demo)

```python
import numpy as np
x = np.array([[1., 0.],    # "the"   3 tokens x 2 features
              [0., 1.],    # "cat"
              [1., 1.]])   # "sat"
y = np.fft.fft2(x).real    # mix along tokens and features, keep the real part
x2 = x.copy(); x2[2] = [2., 0.]          # change ONLY the last token
print((np.fft.fft2(x2).real - y).round(2))
# [[ 0.  2.]
#  [ 0. -1.]
#  [ 0. -1.]]     -> the output row of every token changed
```

After one mixing step, every token's vector depends on all the tokens, which is the job attention does, but here with fixed weights.

## GfG's FNet encoder block (PyTorch)

```python
import torch.nn as nn
import torch.fft as fft

class FNetEncoder(nn.Module):
    def __init__(self, embed_dim, dense_dim):
        super().__init__()
        self.dense_proj = nn.Sequential(nn.Linear(embed_dim, dense_dim), nn.ReLU(),
                                        nn.Linear(dense_dim, embed_dim))
        self.layernorm_1 = nn.LayerNorm(embed_dim)
        self.layernorm_2 = nn.LayerNorm(embed_dim)

    def forward(self, inputs):                       # (batch, tokens, embed_dim)
        fft_real = fft.fft2(inputs).real.float()     # FFT over tokens and features
        x = self.layernorm_1(inputs + fft_real)      # add & norm
        return self.layernorm_2(x + self.dense_proj(x))
```

## GfG's project in steps

1. Load WikiText-2 (`datasets` library). Lowercase, keep letters and `?!.,`, drop lines of 20 characters or fewer.
2. Tokenize with a BERT-style tokenizer (`distilbert-base-uncased-finetuned-sst-2-english`) and pad batches of 16.
3. Add sinusoidal **positional encoding** to the embeddings, as in the Transformer (7.7).
4. Model: 4 FNet encoder blocks + 4 decoder blocks + a Linear layer to the vocabulary. The decoder still uses masked multi-head attention, so only the encoder is attention-free.
5. Train with Adam and cross-entropy (padding id 0 ignored).
6. Generate **greedily**: append the most likely next token until `[SEP]`.

GfG's output ("how are you ? ufc ufc imp ufc...") is mostly repeated tokens, and its training loop scores the decoder against its own input instead of the next token. Treat it as a demo of the architecture: FNet is mainly used as a fast encoder, for example for classification.

## Remember for exams

- FNet = Transformer encoder with self-attention replaced by a 2-D Fourier transform (real part).
- No learned weights in the mixing, n log n instead of n^2: faster, a little less accurate.
- Only the attention sublayer changes: embeddings with positions, feed-forward layers, residual connections and LayerNorm stay.

---

Source: [Text Generation using Fnet](https://www.geeksforgeeks.org/nlp/text-generation-using-fnet/)

Previous: [11.4 Text Generation with an LSTM](04-text-generation-with-lstm.md) | [Chapter 11 home](README.md) | Next: [11.6 Retrieval-Augmented Generation (RAG)](06-retrieval-augmented-generation.md)
