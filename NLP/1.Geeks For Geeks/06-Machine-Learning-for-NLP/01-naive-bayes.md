# 6.1 Naive Bayes

> **In one line:** **Naive Bayes** is a probability-based classifier that uses **Bayes' theorem** and assumes every feature (word) is independent of the others once the class is known.

## Simple idea

A mail sorter has seen thousands of letters. A new letter says "win", "free" and "prize". She asks: how often did each word appear in junk mail, and how often in normal mail? She multiplies the clues for each pile and drops the letter in the pile with the bigger score.

## Key points

- Bayes' theorem turns what we can count, P(words | class), into what we want, P(class | words).
- **Naive assumption**: features are independent given the class. In text, word order and word pairs are ignored, just like Bag of Words (4.2).
- Pick the class with the largest P(y) x P(x1 | y) x ... x P(xn | y). P(X) is the same for every class, so it is dropped.
- GfG also assumes all features are equally important and there is no missing data.
- Good: fast, few parameters, works with little data and many features. Used for spam filtering, sentiment analysis and topic labelling.
- Bad: independence is rarely true, irrelevant words can mislead it, and an unseen word gives a **zero probability** unless we smooth.

## Formula

```text
P(y | X) = P(X | y) x P(y) / P(X)
class    = the y with the largest  P(y) x P(x1 | y) x P(x2 | y) x ... x P(xn | y)
P(w | c) = (count(w, c) + 1) / (words in c + |V|)        <- Laplace smoothing
```

P(y | X) = posterior, P(X | y) = likelihood, P(y) = prior (share of training documents in class y), P(X) = evidence. count(w, c) = times word w appears in class c, |V| = vocabulary size. **Laplace (add-one) smoothing** adds 1 to every count.

## Types

| Type | Features | Good for |
|---|---|---|
| **Multinomial NB** | word counts (or TF-IDF) | most text classification |
| **Bernoulli NB** | 0 or 1: word present or not | short texts, where presence matters more than count |
| **Gaussian NB** | continuous numbers, bell-shaped per class | numeric data, rarely raw text |

## Worked example: spam or ham

Training: spam = "win money now", "win free prize". Ham = "lunch money today", "meeting today".
Priors are 2/4 each. Spam has 6 words, ham has 5, and |V| = 8. New message: **"free money now"**.

| Word | P(word \| spam) | P(word \| ham) |
|---|---|---|
| free | (1+1)/(6+8) = 2/14 | (0+1)/(5+8) = 1/13 |
| money | (1+1)/14 = 2/14 | (1+1)/13 = 2/13 |
| now | (1+1)/14 = 2/14 | (0+1)/13 = 1/13 |

- Spam score = 1/2 x 2/14 x 2/14 x 2/14 = 1/686 = 0.001458
- Ham score = 1/2 x 1/13 x 2/13 x 1/13 = 1/2197 = 0.000455
- P(spam | message) = 0.001458 / (0.001458 + 0.000455) = **0.762**, so the answer is **spam**.

Without smoothing, P(free | ham) = 0/5 = 0, and the ham score is 0 whatever the other words say. GfG works the same steps on a weather table and gets P(play golf = Yes | today) = 0.673.

## Code

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

train = ["win money now", "win free prize", "lunch money today", "meeting today"]
labels = ["spam", "spam", "ham", "ham"]

vec = CountVectorizer()
nb = MultinomialNB(alpha=1.0)            # alpha=1 is Laplace smoothing
nb.fit(vec.fit_transform(train), labels)

test = vec.transform(["free money now", "meeting at lunch"])
print(nb.classes_)                       # ['ham' 'spam']
print(nb.predict(test))                  # ['spam' 'ham']
print(nb.predict_proba(test).round(3))   # [[0.238 0.762] [0.823 0.177]]
```

The 0.762 matches the hand calculation. "at" is not in the training vocabulary, so it is ignored. `GaussianNB` refuses this sparse matrix: it needs `.toarray()`. A full Naive Bayes text classifier is in [Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md) (9.2).

## Remember for exams

- "Naive" = features independent given the class. "Bayes" = Bayes' theorem.
- Multinomial = counts, Bernoulli = present or absent, Gaussian = continuous values.
- Smoothing stops one unseen word from making a whole class impossible.

---

Source: [Naive Bayes Classifiers](https://www.geeksforgeeks.org/machine-learning/naive-bayes-classifiers/)

[Chapter 6 home](README.md) | Next: [6.2 Logistic Regression](02-logistic-regression.md)
