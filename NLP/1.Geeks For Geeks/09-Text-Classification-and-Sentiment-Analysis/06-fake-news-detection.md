# 9.6 Fake News Detection with TensorFlow

> **In one line:** **Fake news detection** is a binary text classifier (REAL or FAKE). GfG builds it in TensorFlow/Keras with frozen **GloVe** embeddings, a Conv1D layer and an LSTM.

## Simple idea

A fact-checker who has read thousands of headlines learns the "smell" of made-up stories: certain words, styles and phrases. The model learns those signals from labelled headlines. Note that it judges the style of the text, not whether the facts are true.

## Key points

- Data: `news.csv` with `title`, `text` and `label` (FAKE or REAL). GfG trains on the **titles** of the first 3,000 rows.
- Labels: `LabelEncoder` sorts the class names, so **FAKE = 0 and REAL = 1**. An output of 0.5 or more means REAL.
- Pre-trained **GloVe** vectors (5.2), 50 numbers per word, fill the embedding matrix. `trainable=False` keeps them fixed: a small form of transfer learning.
- Model: Embedding -> Dropout(0.2) -> Conv1D(64, 5) -> MaxPooling1D(4) -> LSTM(64) -> Dense(1, sigmoid). The CNN finds local phrase patterns (9.5) and the LSTM reads them in order (9.4).
- GfG's result after 50 epochs: about 97% training accuracy but about 75% validation accuracy. That gap is **overfitting**. Fixes: more data (the article text too), more dropout, early stopping, tuning.

**Update:** GfG's text says the encoder gives "0 for REAL, 1 for FAKE". `LabelEncoder` actually gives FAKE = 0, REAL = 1 (checked by running it), which matches GfG's own prediction code.

## Steps

1. Load `news.csv` and drop the extra `Unnamed: 0` column.
2. Encode the labels with `LabelEncoder`.
3. Take 3,000 titles. Turn each into word ids and pad to 54 tokens.
4. Split: the first 10% (300 titles) for testing, the rest for training.
5. Download `glove.6B.50d.txt` and build the **embedding matrix**: row i holds the GloVe vector of word i, zeros for unknown words.
6. Build the model and train it for 50 epochs.
7. Predict a new headline. GfG's example "Karry to go to France in gesture of sympathy" is predicted as fake.

## Code (Keras 3 core)

```python
import numpy as np
from keras import layers

vectorizer = layers.TextVectorization(output_sequence_length=54)  # replaces Tokenizer
vectorizer.adapt(titles)                    # titles: list of 3,000 headline strings
vocab = vectorizer.get_vocabulary()         # index 0 = padding, 1 = [UNK]

matrix = np.zeros((len(vocab), 50), dtype="float32")   # glove: dict word -> vector
for i, word in enumerate(vocab):
    if word in glove:
        matrix[i] = glove[word]
```

```python
import keras

model = keras.Sequential([
    keras.Input(shape=(54,)),
    layers.Embedding(len(vocab), 50, weights=[matrix], trainable=False),  # frozen GloVe
    layers.Dropout(0.2),
    layers.Conv1D(64, 5, activation="relu"),    # 54 -> 50 steps
    layers.MaxPooling1D(pool_size=4),           # 50 -> 12 steps
    layers.LSTM(64),                            # 12 steps -> 64 numbers
    layers.Dense(1, activation="sigmoid"),      # P(REAL)
])
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
```

**Update:** Keras 3 has no `keras.preprocessing.text.Tokenizer` (GfG's `fit_on_texts` / `texts_to_sequences`). Use the `TextVectorization` layer, which lowercases, strips punctuation, builds the vocabulary and pads in one step. Also drop `input_length` from `Embedding`. The `weights=[matrix]` argument still works.

## Remember for exams

- Pipeline: clean -> encode labels -> tokenize and pad -> embed (GloVe) -> Conv1D + LSTM -> sigmoid.
- `trainable=False` = frozen pre-trained embeddings.
- High training accuracy with much lower validation accuracy = overfitting.
- The model learns writing style, not truth, so it can be fooled by fake news written in a normal style.

---

Source: [Fake News Detection Model using TensorFlow in Python](https://www.geeksforgeeks.org/nlp/fake-news-detection-model-using-tensorflow-in-python/)

Previous: [9.5 Text Classification with a CNN](05-cnn-text-classification.md) | [Chapter 9 home](README.md) | Next: [9.7 Sentiment Analysis with VADER](07-sentiment-analysis-with-vader.md)
