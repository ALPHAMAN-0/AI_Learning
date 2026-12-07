# 9.1 Text Classification with scikit-learn

> **In one line:** **Text classification** gives each document one label from a fixed set (spam or ham, sport or space), and scikit-learn builds it in three moves: vectorize, train, evaluate.

## Simple idea

A post office sorts letters into bins by reading the address. A text classifier reads the words of each document and drops it into a bin: "sport", "space", "spam". It learns the sorting rules from letters that were already sorted by hand.

## Key points

- Uses: **sentiment analysis**, **spam detection**, topic labelling, document sorting.
- scikit-learn gives every model the same `fit` / `predict` API, plus evaluation tools and **pipelines**.
- Text must become numbers first: **TF-IDF** (4.3) or word counts (4.2).
- `fit_transform` the vectorizer on the **training** text only, then only `transform` the test text, so nothing from the test set leaks into training.

## Steps (GfG project: baseball vs space posts)

1. Load two categories of the **20 Newsgroups** dataset: `rec.sport.baseball` and `sci.space`.
2. Split 70/30 with `train_test_split`.
3. Vectorize with `TfidfVectorizer(stop_words='english', max_df=0.7)` (drop words found in more than 70% of posts).
4. Train a linear **SVM**, `SVC(kernel='linear')` (6.3).
5. Evaluate with `accuracy_score` and `classification_report`.
6. Predict new text: `transform` it, then `predict`.

```python
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

news = fetch_20newsgroups(subset='all', categories=['rec.sport.baseball', 'sci.space'])  # downloads once
X_train, X_test, y_train, y_test = train_test_split(news.data, news.target, test_size=0.3, random_state=42)
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
clf = SVC(kernel='linear').fit(vectorizer.fit_transform(X_train), y_train)

y_pred = clf.predict(vectorizer.transform(X_test))
print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=news.target_names))
new = vectorizer.transform(["NASA announced the discovery of new exoplanets."])
print(news.target_names[clf.predict(new)[0]])   # GfG: sci.space
```

GfG reports accuracy **0.9966** on 595 test posts. GfG fits TF-IDF on all posts before the split. Splitting first, as above, is the safe habit.

## Evaluation metrics (worked example)

A spam filter checks 10 messages: 4 are spam (positive class), 6 are ham.

```text
                 Predicted spam   Predicted ham
Actual spam         TP = 3           FN = 1
Actual ham          FP = 2           TN = 4

Accuracy  = (TP + TN) / total     = (3 + 4) / 10              = 0.70
Precision = TP / (TP + FP)        = 3 / 5                     = 0.60
Recall    = TP / (TP + FN)        = 3 / 4                     = 0.75
F1        = 2 x P x R / (P + R)   = 2 x 0.60 x 0.75 / 1.35    = 0.67
```

TP = spam caught, FN = spam missed, FP = ham wrongly flagged, TN = ham let through. **Precision**: of the messages flagged, how many were spam? **Recall**: of all spam, how much was caught? **F1**: their harmonic mean, high only when both are high.

```python
from sklearn.metrics import classification_report
y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]   # 1 = spam, 0 = ham
y_pred = [1, 1, 1, 0, 1, 1, 0, 0, 0, 0]
print(classification_report(y_true, y_pred, target_names=["ham", "spam"]))
#               precision    recall  f1-score   support
#          ham       0.80      0.67      0.73         6
#         spam       0.60      0.75      0.67         4
#     accuracy                           0.70        10
#    macro avg       0.70      0.71      0.70        10
# weighted avg       0.72      0.70      0.70        10
```

**Support** = how many true examples the class has. **Macro avg** = plain mean over classes. **Weighted avg** = mean weighted by support.

## Remember for exams

- Accuracy misleads on **imbalanced** data: if 95% of mail is ham, a model that always says "ham" scores 95% but catches no spam (recall 0).
- Precision = TP / (TP + FP), recall = TP / (TP + FN). A spam filter wants high precision (do not lose real mail). Disease screening wants high recall (miss no sick person).
- scikit-learn's `confusion_matrix` has rows = actual, columns = predicted, in label order: `[[TN, FP], [FN, TP]]` for labels 0 and 1.

---

Source: [Text Classification using scikit-learn in NLP](https://www.geeksforgeeks.org/nlp/text-classification-using-scikit-learn-in-nlp/)

[Chapter 9 home](README.md) | Next: [9.2 Text Classification with Naive Bayes](02-naive-bayes-text-classification.md)
