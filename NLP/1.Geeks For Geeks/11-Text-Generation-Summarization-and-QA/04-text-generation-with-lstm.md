# 11.4 Text Generation with an LSTM

> **In one line:** An **LSTM language model** learns to predict the **next character** (or word) from the ones before it. To generate text it predicts, **samples** one token, appends it, and repeats.

## Simple idea

Think of phone autocomplete running in a loop. It guesses the next letter, the guess is accepted, and it guesses again from the longer text. After many steps you get whole sentences. A knob called **temperature** decides whether it always takes the safest guess or sometimes takes a risk.

## Key points

- **Character-level** (GfG): the vocabulary is every distinct character (GfG: 104 characters in 35.7 million characters of text). Small vocabulary and it can invent words, but it needs long training. **Word-level**: the vocabulary is words, so units carry more meaning, but the vocabulary is large and it cannot make new words.
- Training pairs come from the raw text itself: input = 100 characters, target = the same window shifted one step right. This is **next-token prediction**: no labels needed.
- Model: Embedding -> LSTM(`return_sequences=True`) -> Dense(vocab size). It outputs scores (**logits**) for the next character at every step. Loss: sparse categorical cross-entropy with `from_logits=True`.
- Generation: start from a **seed** text, get the next-character probabilities, **sample** one, append it, repeat.
- **Temperature** T divides the logits before softmax. T below 1 is safer and more repetitive. T above 1 is more varied, with more mistakes.

## Worked example: training pairs and temperature

```text
text = "hello world"    vocab = [' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w']   (8 chars)
ids  = [3, 2, 4, 4, 5, 0, 7, 5, 6, 4, 1]
seq_length = 4:  chunk "hello"  ->  input "hell", target "ello"   (h->e, e->l, l->l, l->o)

p = softmax(logits / T)        logits of 3 candidate chars = [2.0, 1.0, 0.1]
T = 0.5  ->  [0.86, 0.12, 0.02]    sharper: nearly always the top char
T = 1.0  ->  [0.66, 0.24, 0.10]    the model's own probabilities
T = 2.0  ->  [0.50, 0.30, 0.19]    flatter: more surprises
```

## Code (Keras 3 core)

```python
import numpy as np
import keras
from keras import layers

vocab_size = len(vocab)                        # GfG: 104 characters
model = keras.Sequential([
    keras.Input(shape=(None,)),                # any number of char ids
    layers.Embedding(vocab_size, 64),
    layers.LSTM(128, return_sequences=True),   # an output at every step
    layers.Dense(vocab_size),                  # logits for the next char
])
model.compile(optimizer="adam",
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
model.fit(dataset, epochs=20)                  # batches of (input, target) windows
```

```python
def generate(model, seed, n=200, temperature=0.8):
    ids = [char2idx[c] for c in seed.lower()]
    for _ in range(n):
        logits = model.predict(np.array([ids[-100:]]), verbose=0)[0, -1]  # last step
        z = logits / temperature
        p = np.exp(z - z.max()); p /= p.sum()              # softmax
        ids.append(np.random.choice(len(p), p=p))          # sample one char
    return "".join(idx2char[ids])                          # idx2char: array of chars
```

GfG builds `dataset` with `tf.data`: cut the id sequence into chunks of 101, split each into input `chunk[:-1]` and target `chunk[1:]`, shuffle, and batch by 64.

**Update:** GfG's loop feeds only the last generated character back into the model. Its LSTM is not **stateful**, so the memory starts empty at every call and the context is lost (`reset_states()` does nothing for a non-stateful layer). Feeding the last 100 characters each time, as above, keeps the context. GfG's sample after 20 epochs ("the uster mp fo haveun fre anth...") is mostly nonsense. Also, in Keras 3 pass the shape with `keras.Input(shape=(None,))` rather than `input_shape=` on the Embedding.

## Remember for exams

- A language model predicts the next token. It is trained on raw text (self-supervised).
- Low temperature = safe and repetitive. High temperature = creative but error-prone. As T goes to 0, sampling becomes **greedy** (always the top token).
- Character-level: tiny vocabulary, many steps. Word-level: big vocabulary, fewer steps.

---

Source: [Text Generation using Recurrent Long Short Term Memory Network](https://www.geeksforgeeks.org/machine-learning/text-generation-using-recurrent-long-short-term-memory-network/)

Previous: [11.3 Text-to-Text Generation with Hugging Face](03-text2text-generation.md) | [Chapter 11 home](README.md) | Next: [11.5 Text Generation with FNet](05-text-generation-with-fnet.md)
