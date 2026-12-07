# 9.2 Text Classification with Naive Bayes

> **In one line:** **Multinomial Naive Bayes** labels a document from its word counts: it picks the class whose words best explain the text, using Bayes' theorem.

## Simple idea

A librarian has read many books by topic. She knows "goal" shows up in sports books and "election" in politics books. Given a new page, she checks which topic's words it matches best. She looks at each word on its own and ignores the order.

## Key points

- The theory (Bayes' theorem, the "naive" independence assumption, Laplace smoothing) is in [6.1 Naive Bayes](../06-Machine-Learning-for-NLP/01-naive-bayes.md). This note only applies it to text.
- **MultinomialNB** is the Naive Bayes for counts, such as word counts or frequencies. It is the usual choice for text.
- Features: **CountVectorizer** (Bag of Words, 4.2). `fit_transform` on training text, `transform` on test text.
- Words the model never saw in training are simply dropped at prediction time.
- Fast, works with little data, a good **baseline**. Weak points: ignores word order and treats words as independent.

## Steps (GfG project: 4 topics)

GfG uses a small CSV of short sentences labelled **Technology, Sports, Politics** and **Entertainment**.

1. Load the `text` and `label` columns with pandas.
2. Split 80/20: `train_test_split(X, y, test_size=0.2, random_state=42)`.
3. Vectorize with `CountVectorizer()`.
4. Train `MultinomialNB()`.
5. Predict the test set. Evaluate with `accuracy_score` and `confusion_matrix` (drawn as a seaborn heatmap).
6. Classify new text.

## Code (tiny data inline, same steps)

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = ["The new phone has a faster chip", "Machine learning powers this app",
         "The team won the football match", "She scored a goal in the final",
         "The minister won the election", "Parliament passed the new law",
         "The film won an award", "The singer released a new album"]
labels = ["Technology", "Technology", "Sports", "Sports",
          "Politics", "Politics", "Entertainment", "Entertainment"]

vectorizer = CountVectorizer()
model = MultinomialNB().fit(vectorizer.fit_transform(texts), labels)  # alpha=1.0 smoothing

new = vectorizer.transform(["I love artificial intelligence and machine learning"])
print(model.predict(new))                  # ['Technology']
print(model.classes_)                      # ['Entertainment' 'Politics' 'Sports' 'Technology']
print(model.predict_proba(new).round(2))   # [[0.15 0.15 0.14 0.57]]
```

Only "machine" and "learning" are in the vocabulary. The other words were never seen, so they are dropped. Those two words alone push the text to Technology (0.57). "The team scored in the final match" comes out as Sports.

## Reading the confusion matrix

Rows are the true class, columns the predicted class. The **diagonal** holds the correct predictions, every other cell is a mistake. In GfG's heatmap the diagonal is Sports 2, Technology 5, Politics 2, Entertainment 6: 15 correct out of 17 test sentences, so

```text
Accuracy = 15 / 17 = 0.882   (GfG prints 88.23529411764706%)
```

The off-diagonal cells show which topics get mixed up, which accuracy alone cannot show.

## Remember for exams

- For text, use **MultinomialNB** on word counts. GaussianNB is for continuous numbers. BernoulliNB is for word present / absent.
- Without smoothing, a word never seen in a class makes that class's probability 0. `alpha=1.0` (Laplace smoothing) prevents it.
- Never `fit` the vectorizer on the test data.

---

Source: [Classification of Text Documents using Naive Bayes](https://www.geeksforgeeks.org/machine-learning/classification-of-text-documents-using-the-approach-of-naive-bayes/)

Previous: [9.1 Text Classification with scikit-learn](01-text-classification-with-scikit-learn.md) | [Chapter 9 home](README.md) | Next: [9.3 Text Classification with Logistic Regression](03-logistic-regression-text-classification.md)
