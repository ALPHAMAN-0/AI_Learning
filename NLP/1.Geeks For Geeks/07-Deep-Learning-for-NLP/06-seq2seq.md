# 7.6 Seq2Seq Models

> **In one line:** A **sequence-to-sequence (Seq2Seq)** model turns one sequence into another, possibly of a different length, with an **encoder** that reads the input and a **decoder** that writes the output.

## Simple idea

Think of a human interpreter. She listens to the whole English sentence and holds its meaning in her head (the context vector). Then she speaks the French sentence word by word. Each word comes from that meaning plus the words she has already said.

## Key points

- **Encoder**: an RNN, LSTM or GRU reads the input token by token. Its final hidden state is the **context vector**, a fixed-length summary of the input.
- **Decoder**: another RNN starts from the context vector and a start token. It predicts one token at a time, each from the context and the tokens before it, until an end token.
- Lengths can differ: "I am a student" (4 words) becomes "Je suis étudiant" (3 words).
- Plain RNNs forget long inputs, so LSTM or GRU cells are normally used.
- Uses: machine translation, summarization, speech-to-text, image captioning, time-series forecasting.
- Downsides: costly to train, hard to interpret, can overfit, weak on rare words.

## Teacher forcing

During training, the decoder gets the **true** previous word as its next input, not its own guess:

```text
decoder input:   <start>   Je     suis    étudiant
target output:   Je        suis   étudiant  <end>
```

Training gets faster, and one early mistake cannot spoil the rest of the sentence. At inference time there is no true answer, so the decoder feeds back its own predictions. GfG's PyTorch code mixes the two with a `teacher_forcing_ratio`.

## The bottleneck and attention

The whole input must squeeze into **one fixed-size vector**. For long sentences, early details get lost and quality drops. This is the **bottleneck problem**. **Attention** fixes it. The decoder keeps all the encoder's hidden states, and at every output step it:

1. scores each encoder state against its own current state,
2. turns the scores into weights with softmax (they add up to 1),
3. uses the weighted sum of the encoder states as a fresh context for this step.

So while writing "étudiant", the decoder can look mostly at "student". The Transformer (7.7) is built from attention alone.

**Beam search**: instead of taking only the single best word at each step (greedy), keep the k best partial sentences and return the best finished one.

## Code (Keras 3 encoder-decoder)

```python
import keras
from keras import layers

enc_in = keras.Input(shape=(None,), dtype="int32")             # source word ids
x = layers.Embedding(5000, 64)(enc_in)
_, h, c = layers.LSTM(128, return_state=True)(x)              # h, c = the context

dec_in = keras.Input(shape=(None,), dtype="int32")             # <start> + target, shifted
y = layers.Embedding(6000, 64)(dec_in)
y = layers.LSTM(128, return_sequences=True)(y, initial_state=[h, c])
out = layers.Dense(6000, activation="softmax")(y)             # next-word probabilities

model = keras.Model([enc_in, dec_in], out)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
```

Training feeds the shifted target as `dec_in` (teacher forcing). To translate a new sentence, you run the decoder one step at a time in a loop. GfG builds the same encoder-decoder with GRUs in PyTorch.

**Update:** GfG translates "I am learning" as "Je suis apprenant", which means "I am a learner". "I am learning" is "J'apprends". This note uses "I am a student" = "Je suis étudiant" instead.

## Remember for exams

- Encoder, then context vector, then decoder. Input and output lengths may differ.
- Teacher forcing feeds the true previous token to the decoder, during training only.
- One fixed context vector is a bottleneck. Attention fixes it by looking at all encoder states.
- Greedy decoding keeps 1 candidate. Beam search keeps k.

---

Source: [seq2seq Model](https://www.geeksforgeeks.org/machine-learning/seq2seq-model-in-machine-learning/)

Previous: [7.5 Gated Recurrent Unit (GRU)](05-gru.md) | [Chapter 7 home](README.md) | Next: [7.7 The Transformer](07-transformers.md)
