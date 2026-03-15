# Ignore warnings to keep output clean
import warnings
warnings.filterwarnings("ignore")

from transformers import AutoTokenizer


# ----------------------------------------
# Basic tokenization example
# ----------------------------------------

# define the sentence to tokenize
sentence = "Hello world!"

# load the pretrained tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

# apply the tokenizer to the sentence and extract token ids
token_ids = tokenizer(sentence).input_ids

print("Token IDs:", token_ids)

# decode each token id
for id in token_ids:
    print(tokenizer.decode(id))


# ----------------------------------------
# Function to visualize tokenization
# ----------------------------------------

# Colors used to highlight tokens
colors = [
    '102;194;165',
    '252;141;98',
    '141;160;203',
    '231;138;195',
    '166;216;84',
    '255;217;47'
]

def show_tokens(sentence: str, tokenizer_name: str):
    """Show tokens with colors for visualization"""

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    token_ids = tokenizer(sentence).input_ids

    print("\nTokenizer:", tokenizer_name)
    print("Vocabulary length:", len(tokenizer))
    print("Tokens:")

    for idx, t in enumerate(token_ids):
        print(
            f'\x1b[0;30;48;2;{colors[idx % len(colors)]}m'
            + tokenizer.decode(t)
            + '\x1b[0m',
            end=' '
        )


# ----------------------------------------
# Text used for tokenizer comparison
# ----------------------------------------

text = """
English and CAPITALIZATION
🎵 鸟
show_tokens False None elif == >= else: two tabs:"    " Three tabs: "       "
12.0*50=600
"""


# ----------------------------------------
# Run tokenizer comparison
# ----------------------------------------

# ----------------------------------------
# Run tokenizer comparisons
# ----------------------------------------

print("\n===== BERT (cased) =====")
show_tokens(text, "bert-base-cased")

print("\n\n===== BERT (uncased) =====")
show_tokens(text, "bert-base-uncased")

print("\n\n===== GPT-2 =====")
show_tokens(text, "gpt2")

print("\n\n===== FLAN-T5 =====")
show_tokens(text, "google/flan-t5-small")

print("\n\n===== StarCoder2 =====")
show_tokens(text, "bigcode/starcoder2-15b")

print("\n\n===== Phi-3 =====")
show_tokens(text, "microsoft/Phi-3-mini-4k-instruct")

print("\n\n===== Qwen2-VL =====")
show_tokens(text, "Qwen/Qwen2-VL-7B-Instruct")