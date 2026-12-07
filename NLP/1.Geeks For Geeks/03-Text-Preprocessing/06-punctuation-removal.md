# 3.6 Punctuation Removal

> **In one line:** **Punctuation removal** deletes symbols such as `! , . ? ;` from text, so that mostly words and numbers remain.

## Simple idea

Before counting gifts, you take off the wrapping paper: the gifts matter, not the paper. But sometimes the paper tells you something, like a big "!!!" that shows strong feeling.

## Key points

- Why remove it: tokens such as `,` and `.` add noise to word counts in BoW and TF-IDF (Chapter 4) and grow the vocabulary.
- Python lists the 32 ASCII punctuation characters in **`string.punctuation`**: `` !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~ ``.
- Three common ways:
  1. Tokenize, then keep tokens where **`word.isalnum()`** is True (GfG's way). It is True only for letters and digits.
  2. `text.translate(str.maketrans('', '', string.punctuation))` on the raw text.
  3. A regex: `re.sub(r'[^\w\s]', '', text)` or `RegexpTokenizer(r'\w+')` (3.1, 3.4).
- **Split sentences first.** The sentence tokenizer needs the full stops to find sentence ends.
- Keep punctuation when it carries meaning: emotion in sentiment ("great!!!"), emoticons `:)`, prices and decimals, emails and URLs.

## Code (GfG example)

```python
import nltk, string
nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize

text = "Hello! Welcome to NLP, using NLTK."
tokens = word_tokenize(text)
print(tokens)    # ['Hello', '!', 'Welcome', 'to', 'NLP', ',', 'using', 'NLTK', '.']
print(' '.join(w for w in tokens if w.isalnum()))                 # Hello Welcome to NLP using NLTK
print(text.translate(str.maketrans('', '', string.punctuation)))  # Hello Welcome to NLP using NLTK
```

**Update:** GfG downloads both `punkt` and `punkt_tab`. NLTK 3.10 needs only `punkt_tab`.

## Watch the side effects

```python
t = "I don't like e-mail spam... It costs $5.50!"
tokens = word_tokenize(t)
print([w for w in tokens if w.isalnum()])
# ['I', 'do', 'like', 'spam', 'It', 'costs']
print([w for w in tokens if w not in string.punctuation])
# ['I', 'do', "n't", 'like', 'e-mail', 'spam', '...', 'It', 'costs', '5.50']
print(t.translate(str.maketrans('', '', string.punctuation)))
# I dont like email spam It costs 550
```

- `isalnum()` dropped `n't`, `e-mail` and `5.50`. The sentence now says "I do like spam": the meaning flipped.
- `w not in string.punctuation` removes only single-symbol tokens, so `...` stays.
- `translate` works on the raw text: "don't" becomes "dont" and "$5.50" becomes "550".
- `string.punctuation` is ASCII only. Curly quotes such as “ ” are not removed.

## Remember for exams

- `isalnum()` is True only when every character is a letter or digit, so any token with a symbol inside is dropped.
- Remove punctuation **after** sentence tokenization, never before it.
- Punctuation removal can delete the negation "n't" and change numbers, so check the output for your task.

---

Source: [How to remove punctuations in NLTK](https://www.geeksforgeeks.org/nlp/how-to-remove-punctuations-in-nltk/)

Previous: [3.5 Stop Word Removal](05-stop-word-removal.md) | [Chapter 3 home](README.md) | Next: [3.7 Stemming](07-stemming.md)
