# 6.3 Support Vector Machines (SVM)

> **In one line:** A **support vector machine (SVM)** finds the boundary (**hyperplane**) that separates two classes with the widest possible **margin**.

## Simple idea

Build a road between two villages. Many roads could split them, but SVM builds the widest one, whose edges touch the nearest houses. Those nearest houses are the **support vectors**: move one and the road moves. Move a far-away house and nothing changes.

## Key points

- **Hyperplane**: w · x + b = 0. Predict +1 if w · x + b >= 0, else -1.
- **Margin**: the gap between the lines w · x + b = +1 and w · x + b = -1. A wider margin usually means better results on new data.
- **Support vectors**: the training points closest to the boundary. Only they fix where it goes.
- **Hard margin**: no point may sit inside the margin or on the wrong side. It only works on perfectly separable data, and one outlier breaks it.
- **Soft margin**: allows some violations through slack values, priced by **C**. **Large C** = few violations, narrow margin, risk of overfitting. **Small C** = wider margin, more violations tolerated.
- **Hinge loss** = max(0, 1 - y x (w · x + b)): zero for points correctly outside the margin, growing for points inside it or on the wrong side.
- **Kernels** compare points as if they were mapped to a higher dimension, without computing that mapping (the **kernel trick**): linear, polynomial, RBF.
- Good: strong in high dimensions, handles outliers with a soft margin. Bad: slow on large data, C and the kernel need tuning, needs feature scaling, hard to interpret.

## Formula

```text
hard margin:  minimize (1/2) x ||w||^2                   with  y_i x (w · x_i + b) >= 1
soft margin:  minimize (1/2) x ||w||^2 + C x (s_1 + ... + s_m)
                                                          with  y_i x (w · x_i + b) >= 1 - s_i,  s_i >= 0
```

w = weight vector (it points across the boundary), b = bias, x_i = training point i, y_i = its label (+1 or -1), ||w|| = length of w, s_i = slack (how far point i breaks the margin), m = number of points. The margin width is 2 / ||w||, so a small ||w|| means a wide margin.

## Why a linear kernel works for text

TF-IDF vectors have thousands of dimensions and are **sparse** (mostly zeros). In that many dimensions, classes are usually separable by a flat boundary already, so RBF adds cost but little accuracy. `LinearSVC` is built for this case and is much faster than `SVC(kernel="linear")` on big data.

## Code

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

train = ["I love this movie", "a great and fun film",
         "what a wonderful story", "the acting was great",
         "I hate this movie", "a boring and bad film",
         "what a terrible story", "the acting was awful"]
labels = ["pos"] * 4 + ["neg"] * 4

vec = TfidfVectorizer()
X = vec.fit_transform(train)
print(X.shape, X.nnz)          # (8, 18) 28  -> 116 of the 144 cells are zero

svm = LinearSVC(C=1.0).fit(X, labels)
test = vec.transform(["a great story", "boring and awful acting"])
print(svm.predict(test))                      # ['pos' 'neg']
print(svm.decision_function(test).round(2))   # [ 0.63 -0.67]
```

The sign of `decision_function` gives the class and its size gives the confidence. `LinearSVC` has no `predict_proba`. It uses the squared hinge loss by default (`loss="hinge"` gives the classic one). With only 8 sentences, every sentence ends up as a support vector. On real data only a small part does.

**Update:** in scikit-learn 1.9, `SVC(probability=True)` is deprecated. Wrap the model in `CalibratedClassifierCV` if you need probabilities.

## Remember for exams

- Support vectors are the only training points that decide the boundary.
- Large C = harder margin (narrow, few training errors). Small C = softer, wider margin.
- The kernel trick gives non-linear boundaries cheaply. For sparse text, a linear kernel is usually enough.

---

Source: [Support Vector Machine (SVM) Algorithm](https://www.geeksforgeeks.org/machine-learning/support-vector-machine-algorithm/)

Previous: [6.2 Logistic Regression](02-logistic-regression.md) | [Chapter 6 home](README.md) | Next: [6.4 Random Forest](04-random-forest.md)
