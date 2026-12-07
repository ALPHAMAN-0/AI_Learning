# 9.7 Sentiment Analysis with VADER

> **In one line:** **VADER** (Valence Aware Dictionary and sEntiment Reasoner) is a **rule-based** sentiment tool: it looks up each word in a scored dictionary (a **lexicon**) and adjusts the scores with rules for capitals, "!", "very", "not" and "but".

## Simple idea

A teacher marks feedback cards with a word list: "excellent" scores high, "disappointed" scores low. Then she applies house rules: words in CAPS count more, "!!!" counts more, "not" flips the meaning. Nothing is trained: the list and the rules are fixed.

## Key points

- No labelled data and no training. Fast, so it suits real-time use. Built for short, informal text (tweets, reviews, chats): it knows emoticons like ":)", slang like "sux", capitals, punctuation, negation and intensifiers.
- `polarity_scores(text)` returns `neg`, `neu`, `pos` (shares of the text, they add up to about 1) and **compound** (one overall score from -1 to +1).
- Label from compound: **>= 0.05 positive**, **<= -0.05 negative**, otherwise **neutral**.
- Two packages: `vaderSentiment` (used by GfG) and NLTK's copy in `nltk.sentiment`. Scores are usually equal, but the lexicons differ a little: "The food is ok." gives 0.296 in NLTK and 0.0 in vaderSentiment 3.3.2.
- Limits: no deep context or sarcasm, unknown words count as 0, mainly English, weaker on long documents, and it cannot learn from new data.

## Code

```python
import nltk
nltk.download('vader_lexicon')                       # one time
from nltk.sentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()
print(sia.polarity_scores("GeeksforGeeks is an excellent platform for learning programming."))
# {'neg': 0.0, 'neu': 0.654, 'pos': 0.346, 'compound': 0.5719}
```

```python
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer   # pip install vaderSentiment

analyzer = SentimentIntensityAnalyzer()
def label(c):
    return "Positive" if c >= 0.05 else "Negative" if c <= -0.05 else "Neutral"

for s in ["The food is good.", "The food is GOOD.", "The food is good!!!",
          "The food is very good.", "The food is not good.",
          "The food is good, but the service is horrible.", "I bought a new phone today."]:
    c = analyzer.polarity_scores(s)["compound"]
    print(f"{c:+.4f}  {label(c):8}  {s}")
# +0.4404  Positive  The food is good.
# +0.5622  Positive  The food is GOOD.
# +0.5826  Positive  The food is good!!!
# +0.4927  Positive  The food is very good.
# -0.3412  Negative  The food is not good.
# -0.5859  Negative  The food is good, but the service is horrible.
# +0.0000  Neutral   I bought a new phone today.
```

GfG's other two sentences score 0.2732 (Positive) and -0.3818 ("I am feeling disappointed...", Negative).

## How the compound score is built (worked example)

```text
compound = x / sqrt(x^2 + 15)
"good" = 1.9  ->  1.9 / sqrt(1.9^2 + 15) = 1.9 / 4.314 = 0.4404
```

x = the sum of the word scores after the rules. 15 is VADER's fixed normalizing constant (alpha), which keeps the result between -1 and +1.

| Sentence | Rule (from the VADER source) | x | compound |
|---|---|---|---|
| The food is good. | "good" = +1.9 | 1.9 | 0.4404 |
| ... GOOD. | CAPS adds 0.733 (only if other words are not in caps) | 2.633 | 0.5622 |
| ... good!!! | each "!" adds 0.292 (at most 4) | 2.776 | 0.5826 |
| ... very good. | booster "very" adds 0.293 | 2.193 | 0.4927 |
| ... not good. | negation multiplies by -0.74 | -1.406 | -0.3412 |
| good, but ... horrible. | before "but" x 0.5, after x 1.5 ("horrible" = -2.5) | 0.95 - 3.75 = -2.8 | -0.5859 |

## Remember for exams

- Compound thresholds: +0.05 and -0.05. Between them is neutral.
- VADER = lexicon + rules, no machine learning. TextBlob (2.4) is also lexicon-based, but gives polarity and subjectivity instead.
- "not" flips and weakens a word (x -0.74). "but" moves the weight to the part after it.

---

Source: [Sentiment Analysis using VADER - Using Python](https://www.geeksforgeeks.org/python/python-sentiment-analysis-using-vader/)

Previous: [9.6 Fake News Detection with TensorFlow](06-fake-news-detection.md) | [Chapter 9 home](README.md) | Next: [9.8 Sentiment Analysis with an RNN](08-sentiment-analysis-with-rnn.md)
