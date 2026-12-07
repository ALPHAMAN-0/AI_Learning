# 9.3 Text Classification with Logistic Regression

> **In one line:** **Logistic regression** for text gives every word a weight, adds up the weights of the words in a document, and turns the total into a class probability with the **sigmoid** function.

## Simple idea

A spam judge holds a score card: "free" earns plus points, "prize" plus points, "lunch" minus points. She adds up the points of the words in a message. A high total means spam. Training is how the card gets its points.

## Key points

- The theory (sigmoid, log loss, decision boundary) is in [6.2 Logistic Regression](../06-Machine-Learning-for-NLP/02-logistic-regression.md). This note applies it to text.
- Flow: text + labels -> **CountVectorizer** (word counts) -> train -> sigmoid gives P(class) -> pick the most likely class -> evaluate.
- Works well with sparse BoW and TF-IDF vectors. Fast, needs far less compute than deep learning, and is a strong **baseline**.
- **Interpretable**: `predict_proba` gives probabilities, and `coef_` holds one weight per word (positive weight = pushes toward class 1).
- Limits: a linear model, so no complex non-linear patterns. It ignores word order and context, and depends on the quality of the vectors.
- Uses: spam detection, sentiment, news topics, chatbot intent, language identification.

## Steps (GfG project: SMS Spam Collection)

1. Load `spam.csv` with `encoding='latin-1'`. Rename `v1` to `label` and `v2` to `text`. Map ham to 0 and spam to 1.
2. Vectorize: `CountVectorizer().fit_transform(data['text'])`.
3. Split 75/25: `test_size=0.25, random_state=42`.
4. Train `LogisticRegression(random_state=42)`.
5. Evaluate with `accuracy_score` and `confusion_matrix`. GfG reports about 97.4% accuracy: 1199 ham and 159 spam right, 35 mistakes, out of 1393 test messages.
6. Classify new messages.

## Code (tiny data inline)

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

texts = ["WINNER! Claim your free cash prize now", "Free entry to win a prize, text WIN",
         "Urgent! Call now to claim your reward", "You have won a free holiday, call now",
         "Are we still meeting for lunch today?", "Can you send me the notes from class",
         "I will call you when I get home", "See you at the game tonight"]
labels = [1, 1, 1, 1, 0, 0, 0, 0]          # 1 = spam, 0 = ham

vectorizer = CountVectorizer()
model = LogisticRegression(random_state=42).fit(vectorizer.fit_transform(texts), labels)

def classify_message(message):
    pred = model.predict(vectorizer.transform([message]))[0]
    return "spam" if pred == 1 else "ham"   # 1 means spam

msg = "WINNER!! You have won a $1000 cash prize. Call now to claim."
print(classify_message(msg))                                       # spam
print(model.predict_proba(vectorizer.transform([msg])).round(2))   # [[0.16 0.84]]
print(classify_message("Can we meet for lunch tomorrow?"))         # ham
```

`predict_proba` gives `[P(ham), P(spam)]`, so this message is spam with probability 0.84. The biggest spam weights (`coef_`) here belong to "now", "free", "to" and "win". "to" is just common in these four spam texts: with tiny data, weights also pick up noise.

**Update:** GfG's `classify_message` returns `"spam" if prediction[0] == 0 else "ham"`. But GfG mapped spam to 1, so its two labels are swapped. Return "spam" when the prediction is 1, as above.

## Naive Bayes vs logistic regression for text

| | Naive Bayes (9.2) | Logistic regression |
|---|---|---|
| Learns | P(words given class), then uses Bayes' theorem | P(class given words) directly |
| Assumption | words are independent within a class | none about independence, but a linear boundary |
| Little data | very good | needs a bit more |
| Related words ("free", "prize") | counts the evidence twice | shares the weight between them |

## Remember for exams

- P(spam) = sigmoid(w . x + b), where x = word counts, w = word weights, b = bias. Predict spam if it is above 0.5.
- Despite its name, logistic regression is a **classification** model.
- Always check the label mapping (GfG's ham/spam bug).

---

Source: [Text Classification using Logistic Regression](https://www.geeksforgeeks.org/machine-learning/text-classification-using-logistic-regression/)

Previous: [9.2 Text Classification with Naive Bayes](02-naive-bayes-text-classification.md) | [Chapter 9 home](README.md) | Next: [9.4 Text Classification with an RNN](04-rnn-text-classification.md)
