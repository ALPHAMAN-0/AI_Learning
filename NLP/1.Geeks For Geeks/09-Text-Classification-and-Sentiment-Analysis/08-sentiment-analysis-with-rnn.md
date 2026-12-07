# 9.8 Sentiment Analysis with an RNN

> **In one line:** An **RNN sentiment model** learns the feeling of a review from labelled examples: words become vectors, a **SimpleRNN** reads them in order, and a sigmoid unit outputs the probability that the review is positive.

## Simple idea

VADER (9.7) uses a fixed word list. An RNN builds its own list by reading thousands of reviews next to their star ratings, like a new food critic who learns the city's taste by studying old reviews. It also learns how word order changes the meaning.

## Key points

- **Learned**, not rule-based: it needs labelled data and training, but it adapts to the domain (food delivery words, slang).
- GfG's data: **Swiggy** food-delivery reviews (columns such as `Review` and `Avg Rating`). Label = 1 (positive) if `Avg Rating > 3.5`, else 0.
- Small model: Embedding(5000 words, 16 numbers each) -> **SimpleRNN(64, tanh)** -> Dense(1, sigmoid). Loss: binary cross-entropy. Optimizer: Adam.
- **Stratified** splits keep the positive / negative ratio the same in the training, validation and test sets.
- A SimpleRNN forgets early words in long texts (vanishing gradient, 7.3). For longer reviews, swap in `LSTM` or `GRU` (7.4, 7.5).
- Note: GfG takes the label from the restaurant's average rating, not from the review itself, so some labels are noisy.

## Steps

1. Load `swiggy.csv` with pandas.
2. Clean: lowercase, and delete every character that is not a-z, 0-9 or a space (`[^a-z0-9\s]`). Make the labels. Drop rows with missing values.
3. Turn each review into word ids: vocabulary of 5,000 words, length 200.
4. Split 80/20 into train and test (stratified), then keep 10% of train for validation.
5. Build and compile the model. Train 5 epochs with batch size 32, then print the test accuracy.
6. Predict a new review: clean it the same way, vectorize, `model.predict`. 0.5 or more means Positive.

## Code (Keras 3 core)

```python
import keras
from keras import layers
from sklearn.model_selection import train_test_split

data["Review"] = data["Review"].str.lower().replace(r"[^a-z0-9\s]", "", regex=True)
data["sentiment"] = data["Avg Rating"].apply(lambda r: 1 if r > 3.5 else 0)
data = data.dropna()

vectorizer = layers.TextVectorization(max_tokens=5000, output_sequence_length=200)
vectorizer.adapt(data["Review"].values)                    # learn the 5,000 top words
X = keras.ops.convert_to_numpy(vectorizer(data["Review"].values))   # (n, 200) word ids
y = data["sentiment"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```

```python
model = keras.Sequential([
    keras.Input(shape=(200,)),
    layers.Embedding(5000, 16, mask_zero=True),     # mask_zero: skip the padding
    layers.SimpleRNN(64, activation="tanh"),
    layers.Dense(1, activation="sigmoid"),           # P(positive)
])
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.1)
```

GfG makes a separate stratified validation set (a second `train_test_split` with `test_size=0.1`) instead of `validation_split`, then tests the sample review "The food was great."

**Update:** GfG uses `Tokenizer` and `pad_sequences`. Keras 3 has no `Tokenizer`, so use `TextVectorization`. Watch the padding side: `pad_sequences` pads at the **front** by default, but `TextVectorization` pads at the **end**. With end padding, a SimpleRNN would read up to 200 zeros after the real words, so set `mask_zero=True`. Also drop `input_length` from `Embedding`.

**Try it on IMDB:** `keras.datasets.imdb.load_data(num_words=5000)` gives movie reviews that are already word ids, with 0/1 labels. Pad them with `keras.utils.pad_sequences(x, maxlen=200)` and train the same model (no `TextVectorization` needed).

## Remember for exams

- RNN sentiment = supervised (needs labels). VADER = rules, no training.
- Pipeline: clean -> tokenize -> pad -> Embedding -> RNN -> sigmoid -> threshold 0.5.
- Use `stratify=y` when one class is much bigger than the other.

---

Source: [Sentiment Analysis with an Recurrent Neural Networks (RNN)](https://www.geeksforgeeks.org/python/sentiment-analysis-with-an-recurrent-neural-networks-rnn/)

Previous: [9.7 Sentiment Analysis with VADER](07-sentiment-analysis-with-vader.md) | [Chapter 9 home](README.md) | Next: [9.9 Summary and Practice](09-summary-and-practice.md)
