# 9.4 Text Classification with an RNN

> **In one line:** An **RNN classifier** reads a text word by word, keeps a running memory (the **hidden state**) of what it has read, and uses that memory at the end to predict the class.

## Simple idea

Reading a review aloud, you keep a running feeling. "The plot was slow..." feels negative. "...but the ending was brilliant" turns it positive. An RNN keeps such a running summary and updates it at every word. At the end, the summary decides the label.

## Key points

- RNN basics (hidden state, vanishing gradient) are in 7.3, the LSTM in 7.4.
- Good for text: it captures **context and word order**, and handles texts of **any length**.
- GfG's model: TextVectorization -> Embedding -> two **Bidirectional LSTM** layers -> Dense -> one output.
- **Bidirectional**: one LSTM reads left to right, a second reads right to left, and their outputs are joined. So every word sees both sides.
- `mask_zero=True` in the Embedding tells the LSTMs to skip the padding (id 0).
- `return_sequences=True` on the first LSTM passes an output for every word to the next LSTM. The last LSTM returns only its final state: one vector per text.
- Limits: slow (word by word, no parallel work), can forget far-back words (vanishing gradient), and its output can change when word order changes.

## Steps (GfG: IMDB movie reviews, positive or negative)

1. Load IMDB with `tensorflow_datasets`: `tfds.load('imdb_reviews', as_supervised=True)`. Shuffle and batch (32).
2. Create `TextVectorization(max_tokens=10000)` and `adapt` it to the training text. It learns the 10,000 most common words.
3. Build the model (below). Compile with binary cross-entropy and Adam.
4. Train 5 epochs, validate on the test set, and plot the accuracy and loss curves.
5. Predict the label of a raw review string.

## Code (Keras 3)

```python
import keras
from keras import layers

encoder = layers.TextVectorization(max_tokens=10000)   # needs TensorFlow installed
encoder.adapt(train_texts)                             # learn the vocabulary

model = keras.Sequential([
    keras.Input(shape=(1,), dtype="string"),           # raw text in
    encoder,                                           # text -> word ids
    layers.Embedding(encoder.vocabulary_size(), 64, mask_zero=True),
    layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
    layers.Bidirectional(layers.LSTM(32)),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid"),             # P(positive)
])
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
```

After `model.fit(train_ds, validation_data=test_ds, epochs=5)`, call `model.predict` on a batch of review strings (shape `(n, 1)`). An output above 0.5 means positive. GfG's sample review ("The movie ... was so good and the animation are so dope. I would recommend my friends to watch it.") comes out positive.

**Update:** GfG's last layer is `Dense(1)` with `from_logits=True`, so it outputs a raw score (a **logit**), yet GfG tests `prediction > 0.5`. A logit must be compared with 0. With a sigmoid output, as above, 0.5 is the right cut-off.

**Update:** In Keras 3, `InputLayer(input_shape=...)` is deprecated: use `keras.Input(shape=(1,), dtype="string")`. The `TextVectorization` layer still needs TensorFlow installed, even in Keras 3.

## Shapes through the model

```text
"great movie, loved it"  -> encoder -> 4 ids -> Embedding -> 4 x 64
BiLSTM(64, return_sequences) -> 4 x 128   (64 forward + 64 backward)
BiLSTM(32)                   -> 64        (final states, 32 + 32)
Dense(64) -> 64 -> Dense(1, sigmoid) -> 1 number between 0 and 1
```

## Remember for exams

- The last recurrent layer (no `return_sequences`) gives one vector per text, and a Dense layer turns it into the label.
- Bidirectional doubles the output size: LSTM(64) becomes 128.
- An RNN keeps word order, so "not bad, good" and "not good, bad" can get different labels. A bag of words sees the same three words in both.

---

Source: [RNN for Text Classifications in NLP](https://www.geeksforgeeks.org/nlp/rnn-for-text-classifications-in-nlp/)

Previous: [9.3 Text Classification with Logistic Regression](03-logistic-regression-text-classification.md) | [Chapter 9 home](README.md) | Next: [9.5 Text Classification with a CNN](05-cnn-text-classification.md)
