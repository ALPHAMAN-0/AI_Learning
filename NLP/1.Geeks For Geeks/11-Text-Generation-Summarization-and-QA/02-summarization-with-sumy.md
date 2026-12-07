# 11.2 Text Summarization with Sumy

> **In one line:** **Sumy** is a small Python library for **extractive** summarization: an algorithm (Luhn, LSA, LexRank, TextRank, KL...) scores every sentence, and Sumy returns the top N sentences in their original order.

## Simple idea

A newspaper editor goes through an article with a highlighter. Each Sumy algorithm is a different rule for which sentence deserves the highlight: one counts important words, one looks for hidden topics, one asks "which sentence is most like all the others?".

## Key points

- Install with `pip install sumy`. Its tokenizer uses NLTK, so run `nltk.download('punkt_tab')` once.
- Parts: a **parser** (`PlaintextParser.from_string(text, Tokenizer("english"))`, or `HtmlParser.from_url(url, ...)` for a web page), a **summarizer**, an optional **Stemmer("english")** and stop words (`get_stop_words("english")`).
- `summarizer(parser.document, 2)` returns the 2 best sentences. A string such as `"20%"` asks for that share of the sentences.
- Preprocessing: `Tokenizer("english").to_words("Machine learning powers modern AI.")` gives `('Machine', 'learning', 'powers', 'modern', 'AI')` (punctuation dropped). Sumy's English stemmer is NLTK's Snowball stemmer: running -> run, coding -> code, algorithms -> algorithm.
- Good: tiny code, no training, no GPU, several algorithms to choose from. Bad: no real understanding, quality depends on the algorithm, weak on very short texts, domain texts may need tuning.

## The algorithms

| Algorithm | Class | How it scores a sentence |
|---|---|---|
| **Luhn** | `luhn.LuhnSummarizer` | frequent "significant" words (stop words removed) and how close together they sit. About O(n^2) |
| **Edmundson** | `edmundson.EdmundsonSummarizer` | your word lists: **bonus** words (+), **stigma** words (-), **null** words (ignored), plus title words and sentence position |
| **LSA** | `lsa.LsaSummarizer` | SVD of the term-sentence matrix (4.5): picks the sentences strongest in the main hidden topics. About O(n^3) |
| **LexRank** | `lex_rank.LexRankSummarizer` | graph of sentences linked by TF-IDF cosine similarity, ranked with a PageRank-style method |
| **TextRank** | `text_rank.TextRankSummarizer` | graph of sentences linked by shared words, ranked with PageRank (damping 0.85) |
| **KL-Sum** | `kl.KLSummarizer` | adds sentences while they keep the summary's word distribution close to the document's (low KL divergence) |
| SumBasic, Reduction | `sum_basic`, `reduction` | word probabilities / sentence similarity |

n = number of sentences. The complexity figures are GfG's.

## Code

```python
# pip install sumy      then once: import nltk; nltk.download('punkt_tab')
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer

text = "AI is transforming industries. Machine learning learns from data. AI improves healthcare."
parser = PlaintextParser.from_string(text, Tokenizer("english"))

for Summarizer in (LuhnSummarizer, LsaSummarizer, LexRankSummarizer):
    summarizer = Summarizer(Stemmer("english"))
    summarizer.stop_words = get_stop_words("english")
    print(Summarizer.__name__, [str(s) for s in summarizer(parser.document, 2)])
```

Each line prints the class name and two of the three sentences, unchanged and in their original order.

```python
from sumy.summarizers.edmundson import EdmundsonSummarizer

summarizer = EdmundsonSummarizer()
summarizer.bonus_words = ("ai", "learning")      # push these sentences up
summarizer.stigma_words = ("industries",)        # push these down
summarizer.null_words = get_stop_words("english")
print([str(s) for s in summarizer(parser.document, 2)])
```

With its default settings, Edmundson raises a `ValueError` unless all three word lists are set. In GfG's run it picks "AI is transforming industries." and "AI improves healthcare."

## Remember for exams

- Sumy is extractive only: sentences are copied, never rewritten. For abstractive summaries use T5 or BART (11.1).
- LexRank and TextRank = sentence graph + PageRank. LSA = SVD. Luhn = word frequency. Edmundson = bonus / stigma / null words. KL-Sum = match the word distribution.
- The summary comes back in document order, not in score order.

---

Source: [Text Summarization with Sumy](https://www.geeksforgeeks.org/nlp/mastering-text-summarization-with-sumy-a-python-library-overview/)

Previous: [11.1 Text Summarization with Hugging Face](01-summarization-with-hugging-face.md) | [Chapter 11 home](README.md) | Next: [11.3 Text-to-Text Generation with Hugging Face](03-text2text-generation.md)
