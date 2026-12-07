# 3.4 Sentence and Word Tokenization in Practice

> **In one line:** NLTK and spaCy give ready-made **sentence tokenizers** and **word tokenizers**. They split the same text in different ways, so pick the one that fits your task.

## Simple idea

Think of cutting a cake. One knife cuts big slices (sentences), a smaller knife cuts bite-size pieces (words). Each knife cuts tricky spots, like "Don't" or "U.S.", in its own way.

## Key points

- Run `nltk.download('punkt_tab')` once before using NLTK's tokenizers.
- `sent_tokenize(text)` uses the pre-trained **Punkt** model (`PunktSentenceTokenizer`). It learned which full stops end a sentence and which belong to abbreviations such as "Mr.".
- `word_tokenize(text)` splits sentences with Punkt, then words with an improved **Treebank** tokenizer. Punctuation becomes separate tokens.
- `TreebankWordTokenizer` follows Penn Treebank rules ("Don't" becomes `Do` + `n't`). Used alone, it splits off only the last full stop of the text.
- `WordPunctTokenizer` splits at every punctuation mark. `RegexpTokenizer(pattern)` keeps what your regex matches (3.1).
- Also in NLTK: `TweetTokenizer` (keeps `:-)`, `#NLP`, `@user`), `WhitespaceTokenizer` and `MWETokenizer` ("New York" to `New_York`).
- spaCy tokenizes with rules plus exceptions. `doc.sents` gives the sentences.

## GfG's examples, current NLTK

```python
import nltk
nltk.download('punkt_tab')       # once
from nltk.tokenize import sent_tokenize, word_tokenize, TreebankWordTokenizer

text = "Hello everyone. Welcome to GeeksforGeeks. You are studying NLP article."
print(sent_tokenize(text))
# ['Hello everyone.', 'Welcome to GeeksforGeeks.', 'You are studying NLP article.']
print(sent_tokenize("Hola amigo. Estoy bien.", language="spanish"))
# ['Hola amigo.', 'Estoy bien.']
t = "Hello everyone. Welcome to GeeksforGeeks."
print(word_tokenize(t))                     # ['Hello', 'everyone', '.', 'Welcome', 'to', 'GeeksforGeeks', '.']
print(TreebankWordTokenizer().tokenize(t))  # ['Hello', 'everyone.', 'Welcome', 'to', 'GeeksforGeeks', '.']
```

**Update:** GfG loads `nltk.data.load('tokenizers/punkt/PY3/english.pickle')`. NLTK 3.10 has no pickle files any more. Use `sent_tokenize(text, language="spanish")` or `PunktTokenizer("spanish")` after downloading `punkt_tab`.

**Update:** GfG says `word_tokenize` just calls `TreebankWordTokenizer`. Today it splits sentences first and then uses an improved Treebank tokenizer (`NLTKWordTokenizer`). That is why it splits "everyone." but plain Treebank does not.

## Same sentence, different tokenizers

```python
from nltk.tokenize import WordPunctTokenizer, RegexpTokenizer
import spacy

s = "Don't stop! The U.S. team won $5.50 at 9:30 a.m."
print(word_tokenize(s))
print(WordPunctTokenizer().tokenize(s))
print(RegexpTokenizer(r'\w+').tokenize(s))
print(s.split())
nlp = spacy.load("en_core_web_sm")   # python -m spacy download en_core_web_sm
print([t.text for t in nlp(s)])
```

Output (a label added in front of each line):

```text
word_tokenize  ['Do', "n't", 'stop', '!', 'The', 'U.S.', 'team', 'won', '$', '5.50', 'at', '9:30', 'a.m', '.']
WordPunct      ['Don', "'", 't', 'stop', '!', 'The', 'U', '.', 'S', '.', 'team', 'won', '$', '5', '.', '50', 'at', '9', ':', '30', 'a', '.', 'm', '.']
Regexp \w+     ['Don', 't', 'stop', 'The', 'U', 'S', 'team', 'won', '5', '50', 'at', '9', '30', 'a', 'm']
split()        ["Don't", 'stop!', 'The', 'U.S.', 'team', 'won', '$5.50', 'at', '9:30', 'a.m.']
spaCy          ['Do', "n't", 'stop', '!', 'The', 'U.S.', 'team', 'won', '$', '5.50', 'at', '9:30', 'a.m.']
```

What to notice:
- **"Don't"**: Treebank-style tokenizers and spaCy give `Do` + `n't`, so the negation survives as a token. `\w+` gives `Don` + `t` and loses the apostrophe.
- **"U.S."** and **"5.50"**: `word_tokenize` and spaCy keep them whole. WordPunct and `\w+` break them into pieces.
- **"a.m."** at the end: `word_tokenize` reads the last full stop as the end of the sentence (`a.m` + `.`). spaCy keeps `a.m.` whole.
- `split()` leaves punctuation stuck to words (`stop!`), so "stop" and "stop!" would count as different words.

## Remember for exams

- `sent_tokenize` uses Punkt. `word_tokenize` = Punkt sentences + improved Treebank words. Both need `punkt_tab` in NLTK 3.10.
- Treebank splits "Don't" into "Do" and "n't". WordPunct splits at every symbol: "Don", "'", "t".
- `RegexpTokenizer(r'\w+')` drops all punctuation, but it also breaks "U.S." and "5.50".

---

Source: [Tokenization in NLP](https://www.geeksforgeeks.org/nlp/nlp-how-tokenizing-text-sentence-words-works/)

Previous: [3.3 What Is Tokenization?](03-what-is-tokenization.md) | [Chapter 3 home](README.md) | Next: [3.5 Stop Word Removal](05-stop-word-removal.md)
