# 6.4 Random Forest

> **In one line:** A **random forest** is an **ensemble** of many decision trees, each built from a random sample of the data and random features, that **vote** on the answer.

## Simple idea

Ask 100 friends instead of one expert. Each friend has read a different random pile of reviews and pays attention to different words. Any one friend can be wrong, but the majority answer is rarely far off.

## Key points

- A **decision tree** is a flowchart of yes or no questions, such as "is the TF-IDF of *great* above 0.2?". One deep tree tends to overfit.
- **Bagging** (bootstrap aggregating): each tree trains on a **bootstrap sample**, n rows drawn with replacement from the n training rows, so every tree sees slightly different data.
- **Random feature subsets**: at each split a tree looks at only a few random features. The scikit-learn default for classification is sqrt(number of features). This keeps the trees different from each other.
- **Voting**: classification takes the majority class, regression takes the average.
- **Feature importance** shows which features (here, words) helped most.
- Good: accurate, less overfitting than one tree, no scaling needed, works for classification and regression. Bad: many trees are slow and use memory, and the forest is hard to interpret.

## Gini impurity

```text
Gini = 1 - (p_1^2 + p_2^2 + ... + p_k^2)
```

p_j = share of class j in a node, k = number of classes. Each tree picks the split that lowers Gini the most.

- 4 pos + 4 neg: 1 - (0.5^2 + 0.5^2) = **0.5** (the most mixed a 2-class node can be).
- 3 pos + 1 neg: 1 - (0.75^2 + 0.25^2) = **0.375**.
- All one class: **0** (a pure node).

## Why it is less common for sparse text

- A TF-IDF matrix has tens of thousands of columns, almost all zero. With 10,000 words, each split checks only sqrt(10,000) = 100 random words, and most of them are missing from most documents, so many splits are weak.
- A tree tests one word at a time. Text classes depend on many small word signals added together, which linear models (6.2, 6.3) and Naive Bayes (6.1) capture directly.
- Hundreds of deep trees over a huge vocabulary are slow and big. Random forest does better on dense features, such as averaged word embeddings ([Chapter 5](../05-Word-and-Document-Embeddings/README.md)) or hand-made features like text length.

## Code

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

train = ["I love this movie", "a great and fun film",
         "what a wonderful story", "the acting was great",
         "I hate this movie", "a boring and bad film",
         "what a terrible story", "the acting was awful"]
labels = ["pos"] * 4 + ["neg"] * 4

vec = TfidfVectorizer()
rf = RandomForestClassifier(n_estimators=100, random_state=0)
rf.fit(vec.fit_transform(train), labels)

test = vec.transform(["a great story", "boring and awful acting"])
print(rf.predict(test))                   # ['pos' 'neg']
print(rf.predict_proba(test).round(2))    # [[0.39 0.61] [0.74 0.26]]  (neg, pos)
```

Here 61 of the 100 trees vote "pos" for the first sentence. The most important words are *wonderful* (0.12), *love* (0.11) and *great* (0.10). Compare the much surer logistic regression in 6.2.

**Update:** scikit-learn does not count plain votes: it picks the class with the highest **average probability** across the trees (soft voting). Also, GfG says scikit-learn cannot take missing values. Since version 1.4, `RandomForestClassifier` accepts NaN values directly.

## Remember for exams

- Random forest = bagging (random rows) + random feature subsets + voting.
- Gini = 1 - sum of p squared. 0 is pure, 0.5 is the worst for two classes.
- For sparse TF-IDF text, linear models are usually faster and better.

---

Source: [Random Forest Algorithm in Machine Learning](https://www.geeksforgeeks.org/machine-learning/random-forest-algorithm-in-machine-learning/)

Previous: [6.3 Support Vector Machines (SVM)](03-support-vector-machines.md) | [Chapter 6 home](README.md) | Next: [6.5 Summary and Practice](05-summary-and-practice.md)
