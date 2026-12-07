# 1.5 Applications of NLP

> **In one line:** **Applications of NLP** are the everyday tools, such as chatbots, voice assistants, translators, grammar checkers and spam filters, that use NLP to work with human language.

## Simple idea

NLP is like the wiring in a house: you do not see it, but it runs many machines. Each time your phone fixes a typo or your inbox hides spam, NLP is working in the background.

## Key points

- NLP handles both **text** and **speech**, in many languages.
- Most applications combine a few core **tasks**: classification, NER, sentiment analysis, translation and text generation.
- The GfG tutorial home groups them as: **voice assistants**, **grammar and text analysis**, **information extraction** (search engines) and **chatbots**.

## The main applications

| Application | What NLP does | Everyday example | Core task (see) |
|---|---|---|---|
| **Chatbots** | Understands the question and its intent, writes a reply, works 24/7 | Website and customer support bots | NLU + NLG (1.2), 11.8 |
| **Search autocomplete** | Predicts the rest of your query from language patterns and past searches | Suggestions under a search box | Language models (4.4) |
| **Search and information extraction** | Finds the relevant pages and facts | Google, DuckDuckGo | NER and relations ([Chapter 10](../10-Information-Extraction-and-Machine-Translation/README.md)) |
| **Voice assistants** | Turns speech into text, finds the command, acts on it | Siri, Alexa, Google Assistant | Speech recognition + NLU |
| **Machine translation** | Changes the language but keeps the meaning | Translation tools, multilingual websites | 10.4, 10.5 |
| **Sentiment analysis** | Labels an opinion as positive, negative or neutral | Reviews, social posts, feedback | [Chapter 9](../09-Text-Classification-and-Sentiment-Analysis/README.md) |
| **Grammar checkers** | Finds spelling and grammar errors, suggests clearer sentences | Grammarly, Microsoft Word, Google Docs | Language models, POS tagging |
| **Email filtering** | Sorts mail into Primary, Promotions, Social and Spam | Email inboxes | Text classification (Chapter 9) |

## Try it: a toy autocomplete

Real autocomplete uses large language models, but the core idea is to count what usually comes next:

```python
from collections import Counter

searches = ["how to cook rice", "how to cook pasta", "how to learn python",
            "how to cook rice fast", "how to learn nlp"]

def suggest(prefix):
    n = len(prefix.split())
    nxt = Counter(s.split()[n] for s in searches if s.startswith(prefix + " "))
    return nxt.most_common()

print(suggest("how to"))       # [('cook', 3), ('learn', 2)]
print(suggest("how to cook"))  # [('rice', 2), ('pasta', 1)]
```

This "count the next word" idea grows into the **n-gram language model** of 4.4.

## Remember for exams

- Classic NLP applications: chatbots, autocomplete, voice assistants, machine translation, sentiment analysis, grammar checking and email filtering.
- Spam filtering and inbox sorting are **text classification**.
- A voice assistant needs **speech recognition** first, then NLU to find the command.

---

Source: [Applications of NLP (Natural Language Processing)](https://www.geeksforgeeks.org/nlp/applications-of-natural-language-processing-2/), [Natural Language Processing (NLP) Tutorial](https://www.geeksforgeeks.org/nlp/natural-language-processing-nlp-tutorial/)

Previous: [1.4 Why NLP Is Important](04-why-nlp-is-important.md) | [Chapter 1 home](README.md) | Next: [1.6 The Future of NLP: Trends](06-future-of-nlp.md)
