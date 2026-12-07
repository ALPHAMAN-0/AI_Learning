# 6.2 Logistic Regression

> **In one line:** **Logistic regression** is a classifier that adds up weighted features and squashes the sum into a probability with the **sigmoid** function.

## Simple idea

A judge scores a movie review. Each happy word adds points, each angry word takes points away. The total is squashed into a "chance of positive" between 0 and 1. Above one half, the review is called positive.

## Key points

- Despite the name, it is for **classification**, not for predicting numbers.
- Steps: z = w · x + b, then p = sigmoid(z), then class 1 if p >= 0.5.
- **Decision boundary**: p = 0.5 exactly where z = 0, so the boundary is the flat line (hyperplane) w · x + b = 0. It is a **linear** model.
- z is the **log-odds**: log(p / (1 - p)) = z. A positive weight pushes toward class 1.
- Weights are found by **maximum likelihood**, which is the same as making the **log loss** as small as possible.
- Types: **binomial** (2 classes), **multinomial** (3 or more classes, uses **softmax**), **ordinal** (ordered classes like low, medium, high).
- GfG assumptions: independent observations, linear log-odds, no extreme outliers, enough data.

## Formulas

```text
z          = w1 x x1 + w2 x x2 + ... + wn x xn + b
sigmoid(z) = 1 / (1 + e^(-z))
log loss   = -[ y x log(p) + (1 - y) x log(1 - p) ]
softmax    = e^(z_i) / (e^(z_1) + e^(z_2) + ... + e^(z_K))
```

x = features (here TF-IDF values), w = weights, b = bias (intercept), p = predicted P(y = 1), y = true label (0 or 1), z_i = score of class i, K = number of classes.

- sigmoid(-2) = 0.119, sigmoid(0) = 0.5, sigmoid(2) = 0.881.
- Log loss for y = 1: p = 0.9 costs 0.105, but p = 0.1 costs 2.303. Confident and wrong is punished hard.

**Update:** GfG's final formula prints e^(-w·X + b). The minus sign must cover the bias too: 1 / (1 + e^(-(w·X + b))).

## Regularization C

scikit-learn adds an L2 penalty that keeps the weights small, to avoid overfitting. **C** is the inverse of its strength: **small C = strong regularization** (probabilities stay near 0.5), large C = weak regularization (fits the training data closely).

## Code

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train = ["I love this movie", "a great and fun film",
         "what a wonderful story", "the acting was great",
         "I hate this movie", "a boring and bad film",
         "what a terrible story", "the acting was awful"]
labels = ["pos"] * 4 + ["neg"] * 4

vec = TfidfVectorizer()
clf = LogisticRegression(C=10).fit(vec.fit_transform(train), labels)

test = vec.transform(["a great story", "boring and awful acting"])
print(clf.predict(test))                      # ['pos' 'neg']
print(clf.predict_proba(test).round(2))       # [[0.19 0.81] [0.83 0.17]]  (neg, pos)
print(clf.decision_function(test).round(2))   # [ 1.48 -1.58]  this is z
```

Check: sigmoid(1.48) = 0.81. The learned weights make sense: great +2.21, love +1.69, hate -1.61, awful -1.55, movie +0.07 (neutral).
P(pos) for "a great story" with other values of C: 0.51 (C = 0.1), 0.57 (C = 1), 0.81 (C = 10), 0.97 (C = 100).

**Update:** in scikit-learn 1.8 and later, `penalty=` is deprecated: set `l1_ratio` (0 = L2, 1 = L1) and `C` instead. The old `multi_class` argument is gone: with 3 or more classes the default solver uses softmax by itself.

More text projects with this model: [Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md) (9.3).

## Remember for exams

- Output is a probability. Threshold 0.5 means z = 0, so the boundary is linear.
- Binary uses sigmoid, multiclass uses softmax. The loss is log loss (cross-entropy), not squared error.
- C is an inverse: smaller C = more regularization.

---

Source: [Logistic Regression in Machine Learning](https://www.geeksforgeeks.org/machine-learning/understanding-logistic-regression/)

Previous: [6.1 Naive Bayes](01-naive-bayes.md) | [Chapter 6 home](README.md) | Next: [6.3 Support Vector Machines (SVM)](03-support-vector-machines.md)
