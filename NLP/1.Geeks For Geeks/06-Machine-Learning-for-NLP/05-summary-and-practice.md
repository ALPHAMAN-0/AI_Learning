# 6.5 Summary and Practice

## Quick summary

- Classic ML for text: turn text into **BoW or TF-IDF** vectors ([Chapter 4](../04-Text-Representation/README.md)), then a classifier learns from labelled examples.
- **Naive Bayes** uses Bayes' theorem plus the **naive** assumption that words are independent given the class: pick the y with the largest P(y) x P(x1 | y) x ... x P(xn | y).
- NB types: **Multinomial** (word counts), **Bernoulli** (word present or not), **Gaussian** (continuous values).
- **Laplace smoothing**: P(w | c) = (count + 1) / (words in c + |V|). It stops an unseen word from giving a zero probability.
- **Logistic regression**: z = w · x + b, p = **sigmoid(z)**, class 1 if p >= 0.5. The boundary z = 0 is linear.
- Logistic regression learns by maximum likelihood, which means minimizing **log loss**. More than two classes use **softmax**.
- **C** in logistic regression and SVM is an inverse: small C = strong regularization (and a wider, softer SVM margin).
- **SVM** finds the hyperplane with the widest **margin** (width 2 / ||w||). The closest points are the **support vectors**.
- **Hard margin** allows no errors. **Soft margin** allows some, priced by C through slack values and the **hinge loss**.
- **Kernels** (linear, polynomial, RBF) give non-linear boundaries through the kernel trick. Sparse text usually needs only a **linear** kernel (`LinearSVC`).
- **Random forest** = many decision trees + **bagging** (bootstrap rows) + random feature subsets (sqrt of the feature count) + **voting**.
- Trees split on **Gini** = 1 - sum of p squared. Random forest is less common for sparse TF-IDF text: linear models are faster and usually better there.
- Updates: `get_feature_names_out()` replaces `get_feature_names()`. In logistic regression, `penalty=` is deprecated (use `l1_ratio`). `SVC(probability=True)` is deprecated in 1.9. Random forests now accept NaN values.

## Practice questions

1. Use the 6.1 training set (spam = "win money now", "win free prize". Ham = "lunch money today", "meeting today") with Laplace smoothing. Classify **"win today"**.
   **Answer:** Spam: 1/2 x (2+1)/14 x (0+1)/14 = 3/392 = 0.00765. Ham: 1/2 x (0+1)/13 x (2+1)/13 = 3/338 = 0.00888. P(ham) = 0.00888 / (0.00765 + 0.00888) = **0.537**, so **ham**, barely. scikit-learn's `MultinomialNB` gives the same [0.537 0.463].
2. In the same example without smoothing, what is the ham score of "free money now"? Why is this a problem?
   **Answer:** **0**, because "free" never appeared in ham (0/5). One unseen word wipes out the class, whatever the other words say. This is the zero-frequency problem.
3. A logistic regression has w = [1.5, -2.0], b = 0.3. The input is x = [1, 1]. Find p and the class.
   **Answer:** z = 1.5 - 2.0 + 0.3 = -0.2. p = 1 / (1 + e^0.2) = **0.450**, below 0.5, so **class 0**.
4. Find the log loss when the true label is 1 and p = 0.8. Then when the true label is 0 and p = 0.8.
   **Answer:** -log(0.8) = **0.223**. -log(1 - 0.8) = -log(0.2) = **1.609**. A confident wrong answer costs about 7 times more.
5. A node holds 6 spam and 2 ham. A split sends 5 spam to the left, and 1 spam + 2 ham to the right. Find the parent Gini, the weighted child Gini and the gain.
   **Answer:** Parent: 1 - (0.75^2 + 0.25^2) = 0.375. Left: 0 (pure). Right: 1 - ((1/3)^2 + (2/3)^2) = 0.444. Weighted: 5/8 x 0 + 3/8 x 0.444 = 0.167. Gain = 0.375 - 0.167 = **0.208**.
6. True or false: in an SVM, deleting a training point far from the margin changes the boundary.
   **Answer:** **False.** Only the support vectors (the points on or inside the margin) decide the boundary.
7. You have 100,000 news articles as TF-IDF vectors with 200,000 features. Which model would you try first, and which would you avoid?
   **Answer:** Try **LinearSVC** or **logistic regression** (Multinomial NB as a quick baseline). Avoid random forest: on so many sparse features each split sees few useful words, and hundreds of deep trees are slow.
8. You must rank emails by "how likely is this spam". Which models give that directly?
   **Answer:** **Logistic regression** and **Naive Bayes** (`predict_proba`). `LinearSVC` gives only a signed score from `decision_function`. (NB probabilities are often too extreme, but the ranking is still useful.)
9. You raise C in logistic regression from 1 to 100. What happens?
   **Answer:** Weaker regularization: bigger weights and probabilities further from 0.5, with more risk of overfitting. In 6.2, P(pos) for "a great story" went from 0.57 to 0.97.
10. Spot the two bugs:
    ```python
    vec = TfidfVectorizer()
    X_train = vec.fit_transform(train)
    X_test = vec.fit_transform(test)
    print(vec.get_feature_names())
    ```
    **Answer:** (1) The test data must use `vec.transform(test)`. Fitting again builds a new vocabulary, so the columns no longer match the model. (2) `get_feature_names()` was removed in scikit-learn 1.2. Use `get_feature_names_out()`.

---

Source: [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [6.4 Random Forest](04-random-forest.md) | [Chapter 6 home](README.md) | Next chapter: [Chapter 7: Deep Learning for NLP](../07-Deep-Learning-for-NLP/README.md)
