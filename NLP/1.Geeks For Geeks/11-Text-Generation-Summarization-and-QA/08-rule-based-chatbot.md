# 11.8 Building a Rule-Based Chatbot

> **In one line:** A **rule-based chatbot** answers by matching the user's message against hand-written patterns (regular expressions) and replying with the answer tied to the first pattern that matches.

## Simple idea

A receptionist works from a card: "If they say hello, say: Hello, how can I help?" "If they ask for opening hours, say: 9 to 5." Anything not on the card gets "Sorry, could you rephrase?". She is predictable, but she cannot handle a question nobody wrote down.

## Key points

- **Pattern matching** with regex (3.1). Replies are **predictable** and consistent, so the bot is easy to control and test. Good for repetitive, expected questions.
- NLTK has a ready engine: `nltk.chat.util.Chat(pairs, reflections)`. `pairs` is a list of `[pattern, list of replies]`.
- Patterns are tried **in order**, with `match` (from the start of the message) and ignoring case. The **first match wins**, and one reply is picked at random from its list.
- `%1`, `%2` in a reply insert the text caught by the pattern's groups, such as `(.*)`.
- **reflections** swap the pronouns in that caught text: "i am" -> "you are", "my" -> "your", "you" -> "me". The caught text is also lowercased.
- Always end with a catch-all `(.*)` fallback. `Chat` also has `converse()`, a ready input loop (type "quit" to stop).

## Code

```python
from nltk.chat.util import Chat, reflections

pairs = [
    [r"(hi|hello|hey)\b", ["Hello! How can I help you today?"]],
    [r"my name is (.*)", ["Nice to meet you, %1!"]],
    [r"i feel (.*)", ["Why do you feel %1?"]],
    [r"(.*)\bjoke\b", ["Why don't skeletons fight? They don't have the guts!"]],
    [r"bye|exit", ["Goodbye!"]],
    [r"(.*)", ["Sorry, I did not understand. Could you rephrase?"]],   # fallback
]
bot = Chat(pairs, reflections)
for msg in ["Hello", "My name is Sara", "I feel sad about my exam",
            "Tell me a joke", "history is fun", "bye"]:
    print("You:", msg, "| Bot:", bot.respond(msg))
```

```text
You: Hello | Bot: Hello! How can I help you today?
You: My name is Sara | Bot: Nice to meet you, sara!
You: I feel sad about my exam | Bot: Why do you feel sad about your exam?
You: Tell me a joke | Bot: Why don't skeletons fight? They don't have the guts!
You: history is fun | Bot: Sorry, I did not understand. Could you rephrase?
You: bye | Bot: Goodbye!
```

"my exam" became "your exam" (reflections), and "Sara" became "sara" (the caught text is lowercased).

**Pitfalls in GfG's patterns:** the greeting rule `r"hi|hello|hey"` has no word boundary, so "history is fun" starts with "hi" and gets "Hello! How can I help you today?". Adding `\b`, as above, fixes it. Order also matters: with GfG's list, "Hey, what is your name?" hits the greeting rule first and never reaches the name rule.

**Update:** GfG downloads `punkt` and `averaged_perceptron_tagger`, but `Chat` needs no NLTK data at all. (In NLTK 3.10 those resources are named `punkt_tab` and `averaged_perceptron_tagger_eng`.)

## Rule-based vs ML chatbots

| | Rule-based | ML / LLM-based |
|---|---|---|
| How it answers | fixed patterns -> fixed replies | learns from data, then generates or retrieves an answer |
| Data needed | none, only rules | many example chats, or a pre-trained LLM |
| Predictable | fully | less (it can hallucinate) |
| New wording | fails if no pattern matches | usually copes |
| Best for | FAQs, menus, simple forms | open conversation |

## Remember for exams

- The first matching pattern wins: put specific patterns before general ones and the `(.*)` fallback last.
- `reflections` turns "my exam" into "your exam" in the reply.
- Rule-based = no learning and no understanding: easy to control, hard to scale.

---

Source: [Building a Rule-Based Chatbot with Natural Language Processing](https://www.geeksforgeeks.org/nlp/building-a-rule-based-chatbot-with-natural-language-processing/)

Previous: [11.7 Generative QA and Data Management](07-generative-qa-and-data-management.md) | [Chapter 11 home](README.md) | Next: [11.9 Summary and Practice](09-summary-and-practice.md)
