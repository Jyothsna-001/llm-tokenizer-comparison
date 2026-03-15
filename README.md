# Comparing Trained LLM Tokenizers

This project explores how different Large Language Model (LLM) tokenizers process and split text.
Tokenization is one of the most fundamental steps in Natural Language Processing (NLP), as models do not directly understand text but rather operate on tokens (numerical representations of text).

The goal of this experiment is to compare tokenization strategies used by several popular LLMs and observe how they treat different types of input such as:

* Capitalization
* Unicode characters
* Programming keywords
* Mathematical expressions
* Tabs and whitespace
* Special symbols

---

# Project Objective

The main objective of this project is to understand how different pretrained tokenizers handle the same input text.

By comparing tokenization results across models, we can observe:

* Differences in vocabulary sizes
* Token splitting strategies
* Handling of special characters
* Handling of programming syntax
* Handling of multilingual text

---

# Models Compared

The following pretrained tokenizers were used in this project:

| Model                    | Organization | Year | Primary Use             |
| ------------------------ | ------------ | ---- | ----------------------- |
| BERT (bert-base-cased)   | Google       | 2018 | NLP understanding       |
| BERT (bert-base-uncased) | Google       | 2018 | Case-insensitive NLP    |
| GPT-2                    | OpenAI       | 2019 | Text generation         |
| FLAN-T5                  | Google       | 2022 | Instruction-tuned tasks |
| StarCoder2               | BigCode      | 2024 | Code generation         |
| Phi-3                    | Microsoft    | 2024 | Efficient reasoning     |

---

# Installation

Clone the repository and install the required library.

```bash
pip install transformers
```

---

# Project Structure

```
Python_test_tokenizer
│
├── tokenizer_lab.py
├── README.md
├── Screenshots
│   ├── bert_tokenizer_output.png
│   ├── bert_uncased_output.png
│   ├── gpt2_output.png
│   ├── flan_t5_output.png
│   ├── starcoder_output.png
│   └── phi3_output.png
```

---

# Sample Input Text Used

The following input text was used to evaluate the tokenization strategies:

```
English and CAPITALIZATION
🎵 鸟
show_tokens False None elif == >= else: two tabs:"    " Three tabs: "       "
12.0*50=600
```

This input was intentionally chosen to test multiple aspects of tokenization such as:

* English words
* uppercase words
* Unicode characters
* emojis
* programming keywords
* comparison operators
* whitespace handling
* numbers and mathematical expressions

---

# How the Code Works

The project uses the HuggingFace Transformers library and the `AutoTokenizer` class to load pretrained tokenizers.

Example:

```
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
```

The tokenizer converts text into tokens and token IDs.

Example output:

```
Token IDs: [101, 8667, 1362, 106, 102]

[CLS]
Hello
world
!
[SEP]
```

---

# Token Visualization

A custom function called `show_tokens()` is implemented to visualize tokens using different colors in the terminal.

This helps easily identify how each tokenizer splits text.

Example:

```
show_tokens(text, "bert-base-cased")
```

---

# Key Observations

### 1. BERT Tokenization (WordPiece)

BERT uses **WordPiece tokenization**.

Example:

```
CAPITALIZATION
↓
CAP ##ITAL ##IZATION
```

This approach breaks rare words into smaller subword pieces.

---

### 2. GPT-2 Tokenization (Byte Pair Encoding)

GPT-2 uses **Byte Pair Encoding (BPE)**.

This method often keeps larger chunks of words intact and works well for text generation tasks.

---

### 3. FLAN-T5 Tokenization (SentencePiece)

FLAN-T5 uses **SentencePiece tokenization**, which works well with multilingual text and does not rely strictly on whitespace splitting.

---

### 4. StarCoder2 Tokenization (Code-optimized)

StarCoder2 is trained primarily on programming languages.

It preserves programming tokens like:

```
elif
==
>=
```

This makes it better suited for code generation tasks.

---

### 5. Phi-3 Tokenization

Phi-3 is designed to be a **small but powerful language model**.

Its tokenizer balances efficiency and accuracy, allowing it to perform well even with limited compute resources.

---

# Example Outputs

## BERT Tokenizer Output

![BERT Output](Screenshots/bert_tokenizer_output.png)

---

## BERT Uncased Output

![BERT Uncased](Screenshots/bert_uncased_output.png)

---

## GPT-2 Tokenizer Output

![GPT2 Output](Screenshots/gpt2_output.png)

---

## FLAN-T5 Tokenizer Output

![FLAN Output](Screenshots/flan_t5_output.png)

---

## StarCoder2 Tokenizer Output

![StarCoder Output](Screenshots/starcoder_output.png)

---

## Phi-3 Tokenizer Output

![Phi3 Output](Screenshots/phi3_output.png)

---

# Conclusion

This experiment highlights the importance of tokenizer design in modern language models.

Even when the same text is provided as input, different tokenizers split it differently depending on their training objectives.

Key takeaways:

* Tokenizers influence how models interpret text.
* Code-focused models preserve programming tokens better.
* Multilingual models handle Unicode characters more efficiently.
* Subword tokenization helps models handle rare words.

Understanding tokenization is essential for building and evaluating LLM systems.

---

# Author

Jyothsna MSRL

Generative AI | LLM Evaluation | Prompt Engineering
