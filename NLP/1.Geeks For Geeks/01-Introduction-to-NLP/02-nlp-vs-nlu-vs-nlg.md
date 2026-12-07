# 1.2 NLP vs NLU vs NLG

> **In one line:** **NLP** is the whole field of working with human language. **NLU** (Natural Language Understanding) is the part that finds the meaning of the input, and **NLG** (Natural Language Generation) is the part that writes the output text.

## Simple idea

Think of a waiter. Listening to your order and working out what you really want is **NLU**. Saying "Two coffees, coming right up" is **NLG**. The whole job of taking, noting and answering orders is **NLP**.

## Key points

- **NLP** is the umbrella. It covers all computer methods for language, from preparing text to finding patterns in it. NLU and NLG sit inside it.
- NLP can be adapted to the special words of one field, such as law, medicine or finance (**domain-specific** processing).
- **NLU** reads the input: the user's **intent** (what they want), the key details and the context.
- **Negation**, ambiguous words and missing context can flip the meaning, so they make NLU hard. "I do **not** want coffee" is the opposite of "I want coffee".
- **NLG** turns data or system results into clear text for people.
- NLG can fit its text to the reader: a technical answer for an expert, a simple summary for a beginner.

## Example: one chatbot turn

```text
User:  "Book a table for two at 7 pm."
NLU:   intent = book_table, people = 2, time = 7 pm      (understand)
       ... the system books the table ...
NLG:   "Done! Your table for two is booked for 7 pm."     (generate)
```

Finding the intent is **intent classification**. Filling in the details (people, time) is **slot filling**.

## Comparison

| Basis | NLP | NLU | NLG |
|---|---|---|---|
| Typical tasks | POS tagging, text classification, dependency parsing | Intent classification, slot filling, coreference resolution | Content selection, sentence aggregation, surface realization |
| Main risk | Early mistakes spread to later steps | A wrong intent gives a wrong reply | Text that is not supported by facts, or is false |
| Common metrics | Precision, recall, F1-score | Intent accuracy, slot-level F1-score | BLEU, ROUGE, human judgement |
| History | Rules, then statistics, then neural networks | Transformer models improved reading in context | Templates, then neural generation |
| How hard to evaluate | Usually easy with labelled data | Depends on clear intent labels | Harder: fluency and relevance are partly a matter of opinion |

The new terms in one line each:

- **Coreference resolution**: finding words that refer to the same thing ("Riya ... she").
- **Content selection** decides what to say. **Sentence aggregation** joins facts into sentences. **Surface realization** produces the final words.
- **BLEU** and **ROUGE** score generated text by how many words and word groups it shares with human-written text.

## Remember for exams

- NLU and NLG are **parts (subsets) of NLP**. NLU = text to meaning. NLG = meaning or data to text.
- A chatbot uses both: NLU on the user's message, NLG for the reply.
- The NLU risk is a **wrong intent**. The NLG risk is **unsupported or made-up facts**.
- NLG is the hardest to evaluate, because many different outputs can be good.

---

Source: [NLP vs NLU vs NLG](https://www.geeksforgeeks.org/nlp/nlp-vs-nlu-vs-nlg/)

Previous: [1.1 What Is NLP?](01-what-is-nlp.md) | [Chapter 1 home](README.md) | Next: [1.3 Phases of NLP](03-phases-of-nlp.md)
