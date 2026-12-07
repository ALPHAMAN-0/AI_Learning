# 9.5 Text Classification with a CNN

> **In one line:** A **CNN text classifier** slides small filters over the word vectors of a text, so each filter learns to spot a short phrase (an **n-gram**) that signals the class.

## Simple idea

Scan a long review through a small window that shows 5 words at a time. Some windows light up: "one of the best", "a total waste of". For each kind of phrase you remember only the brightest light, wherever it was. That is convolution followed by max pooling.

## Key points

- Layers: **Embedding** (words to vectors) -> **Conv1D** (filters slide along the words) -> **pooling** -> Dense layers -> output.
- A filter with `kernel_size=k` looks at k neighbouring words at once, so it acts as a learned **k-gram detector**. Sizes 3, 4 and 5 catch short and longer phrases. Mixing several sizes covers more patterns.
- **GlobalMaxPooling1D** keeps only the largest value of each filter over the whole text. It answers "did this phrase appear anywhere?", so the position does not matter and any length gives a fixed-size vector.
- No hand-made features. Fast, because all windows are computed in parallel (an RNN must go word by word).
- GfG: typical accuracy is 85 to 95% on clear tasks such as sentiment.
- Problems to watch: noisy labels, class imbalance, a new domain (movie reviews vs medical text), overfitting. Fixes: dropout 0.2 to 0.5, L2 regularization, early stopping, several filter sizes.

## Steps (GfG: IMDB)

1. `keras.datasets.imdb.load_data(num_words=10000)`: 25,000 training and 25,000 test reviews, already turned into word ids (top 10,000 words kept).
2. Pad or cut every review to 500 ids with `pad_sequences`.
3. Build the model. Compile with Adam and binary cross-entropy.
4. Train 5 epochs (batch 32, 20% validation), then evaluate on the test set.

## Code (Keras 3)

```python
import keras
from keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.imdb.load_data(num_words=10000)
x_train = keras.utils.pad_sequences(x_train, maxlen=500)
x_test = keras.utils.pad_sequences(x_test, maxlen=500)

model = keras.Sequential([
    keras.Input(shape=(500,)),
    layers.Embedding(10000, 100),                                   # -> 500 x 100
    layers.Conv1D(filters=128, kernel_size=5, activation="relu"),   # -> 496 x 128
    layers.GlobalMaxPooling1D(),                                    # -> 128
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, batch_size=32, epochs=5, validation_split=0.2)
```

`model.evaluate(x_test, y_test)` then returns `[loss, accuracy]`.

**Update:** Keras 3 deprecated `input_length` in `Embedding` ("Just remove it"). `pad_sequences` is now `keras.utils.pad_sequences` (the old `keras.preprocessing.sequence` path also still works).

## Shapes and sizes (worked numbers)

```text
Conv1D output length = L - k + 1               = 500 - 5 + 1           = 496 windows
Conv1D weights       = k x d x filters + filters = 5 x 100 x 128 + 128  = 64,128
Embedding weights    = vocab x d                = 10,000 x 100          = 1,000,000
After GlobalMaxPooling1D: one number per filter = 128 features
```

L = sequence length, k = kernel size (words per window), d = embedding size.

## CNN vs RNN for text

| | CNN (Conv1D) | RNN / LSTM (9.4) |
|---|---|---|
| Reads | local windows of k words | word by word, whole text |
| Good at | key phrases anywhere in the text | long-range order and context |
| Speed | fast, parallel | slower, step by step |

## Remember for exams

- Conv1D over word vectors = n-gram detector, with n = `kernel_size`.
- GlobalMaxPooling1D gives one value per filter (the max), so the result does not depend on where the phrase was.
- Number of filters = number of features after global max pooling.

---

Source: [Text classification using CNN](https://www.geeksforgeeks.org/nlp/text-classification-using-cnn/)

Previous: [9.4 Text Classification with an RNN](04-rnn-text-classification.md) | [Chapter 9 home](README.md) | Next: [9.6 Fake News Detection with TensorFlow](06-fake-news-detection.md)
