# Video 8: Let's Build the GPT Tokenizer

Source: https://youtu.be/zduSFxRajkE

This video covers tokenization, the process of converting raw text into numbers that a neural network can process. Tokenization is one of the most important and most underrated parts of LLMs.


## Why Tokenization Matters

Neural networks only understand numbers. Text is characters. We need to convert text to numbers.

The naive approach: one number per character. "hello" = [104, 101, 108, 108, 111] (ASCII codes).

Problem: sequences become very long. A 1000-word essay might be 5000+ characters. Attention is O(T^2), so long sequences are expensive.

Better approach: group common character sequences into single tokens. "hello" might be one token instead of 5. Now sequences are shorter and attention is cheaper.

Telugu analogy: When you write a message in Telugu, you don't spell out each letter separately. You write whole aksharas (syllables). "ka" is one unit, not "k" + "a". Tokenization is similar, it groups characters into meaningful chunks.


## Byte Pair Encoding (BPE)

BPE is the tokenization algorithm used by GPT-2, GPT-3, GPT-4, and most modern LLMs.

The algorithm:
1. Start with individual bytes (256 possible tokens)
2. Find the most frequent pair of consecutive tokens in the training data
3. Merge that pair into a new token
4. Repeat steps 2-3 until you reach your desired vocabulary size

Example with text "aaabdaaabac":

Step 0: vocabulary = {a, b, c, d}
Most frequent pair: "aa" (appears 4 times)
Merge "aa" -> "Z"
Text becomes: "ZabdZabac"

Step 1: Most frequent pair: "Za" (appears 2 times) and "ab" (appears 2 times)
Pick one, say "ab" -> "Y"
Text becomes: "ZYdZYac"

Step 2: Most frequent pair: "ZY" (appears 2 times)
Merge "ZY" -> "X"
Text becomes: "XdXac"

And so on until we reach the desired vocabulary size.


## Why BPE Works Well

1. Common words become single tokens: "the", "and", "is" are each one token
2. Rare words are broken into subwords: "karthik" might be "kar" + "thik"
3. Any text can be tokenized: even completely new words are broken into known subword pieces
4. No out-of-vocabulary problem: since we start from bytes, every possible byte sequence can be represented

Telugu analogy: Think of it like shortcuts in texting. Common phrases get shortened: "btw" for "by the way", "omw" for "on my way". BPE automatically discovers these shortcuts from data.


## The Byte Level

GPT-2 and later models work at the byte level, not the character level.

Every piece of text is first converted to UTF-8 bytes. UTF-8 encodes every character as 1-4 bytes.

- ASCII characters (English letters, digits): 1 byte each
- Telugu characters: 3 bytes each
- Emoji: 4 bytes each

So the base vocabulary is 256 (all possible byte values). BPE merges are applied on top of this.

```python
text = "hello"
tokens = list(text.encode("utf-8"))  # [104, 101, 108, 108, 111]

text = "నమస్కారం"
tokens = list(text.encode("utf-8"))  # many bytes, Telugu chars are 3 bytes each
```

This means the tokenizer can handle ANY language, ANY script, ANY emoji, without special handling.


## Implementing BPE from Scratch

```python
def get_stats(ids):
    """Count frequency of consecutive pairs"""
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    """Replace all occurrences of pair with new token idx"""
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids
```

Training the tokenizer:
```python
vocab_size = 276  # 256 bytes + 20 merges
num_merges = vocab_size - 256

ids = list(tokens)  # start with raw bytes
merges = {}

for i in range(num_merges):
    stats = get_stats(ids)
    pair = max(stats, key=stats.get)  # most frequent pair
    idx = 256 + i  # new token id
    ids = merge(ids, pair, idx)
    merges[pair] = idx
    print(f"merge {i+1}: {pair} -> {idx}")
```

The merges dictionary is the trained tokenizer. It defines the order of merges to apply.


## Encoding (Text to Tokens)

```python
def encode(text):
    tokens = list(text.encode("utf-8"))
    while len(tokens) >= 2:
        stats = get_stats(tokens)
        # Find the pair with the lowest merge index (earliest merge)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        idx = merges[pair]
        tokens = merge(tokens, pair, idx)
    return tokens
```

Key: we apply merges in the ORDER they were learned (lowest merge index first). This ensures deterministic encoding.


## Decoding (Tokens to Text)

```python
vocab = {idx: bytes([idx]) for idx in range(256)}
for (p0, p1), idx in merges.items():
    vocab[idx] = vocab[p0] + vocab[p1]

def decode(ids):
    tokens = b"".join(vocab[idx] for idx in ids)
    text = tokens.decode("utf-8", errors="replace")
    return text
```

Each token maps to a byte sequence. Concatenate all byte sequences and decode from UTF-8.


## GPT-2's Tokenizer: tiktoken

OpenAI released their tokenizer as the tiktoken library.

```python
import tiktoken
enc = tiktoken.get_encoding("gpt2")

tokens = enc.encode("hello world")
text = enc.decode(tokens)
```

GPT-2 vocabulary size: 50,257 tokens (256 bytes + 50,000 merges + 1 special token)
GPT-4 vocabulary size: ~100,000 tokens


## Special Tokens

Beyond the BPE tokens, models have special tokens for structure:

- End of text token: signals the end of a document. GPT-2 uses token 50256 for this.
- Padding token: used to fill sequences to a fixed length in batches.
- In chat models like ChatGPT, there are additional special tokens to mark system messages, user messages, and assistant responses.

Special tokens are NOT created by BPE merges. They are manually added to the vocabulary and handled separately during encoding.

When you encode text, the encoder first checks for special tokens, splits around them, then applies BPE to the remaining text.


## GPT-2's Regex Pattern

GPT-2 doesn't just blindly apply BPE to raw text. It first splits text into chunks using a regex pattern:

```python
import regex
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

This pattern splits text into:
- Contractions: 's, 'd, 'm, 't, 'll, 've, 're
- Words (with optional leading space)
- Numbers (with optional leading space)
- Punctuation/symbols
- Whitespace

BPE merges are then applied WITHIN each chunk, never across chunk boundaries.

Why? Without this, BPE might merge a space at the end of one word with the first letter of the next word. "dog cat" might create a token "g c" which is useless. The regex prevents this.

GPT-4 uses a different, more refined pattern that handles whitespace and numbers better.


## Vocabulary Size Tradeoffs

Small vocabulary (e.g., 256 bytes):
- Sequences are very long (each character is a token)
- Attention is expensive (O(T^2))
- Embedding table is small
- Model needs more layers to understand patterns

Large vocabulary (e.g., 100,000+ tokens):
- Sequences are shorter (common words are single tokens)
- Attention is cheaper
- Embedding table is huge (each token needs its own embedding vector)
- Rare tokens don't get trained well (they appear infrequently)

The sweet spot is somewhere around 32K-100K tokens for most modern models.


## Tokenization Artifacts and Gotchas

Tokenization causes many weird LLM behaviors:

1. Trailing whitespace matters: "hello" and "hello " tokenize differently. The model might behave differently for each.

2. Case sensitivity: "Hello" and "hello" are different tokens. The model has to learn separately that they mean similar things.

3. Numbers are weird: "123" might be one token, but "1234" might be "123" + "4". The model struggles with arithmetic because numbers aren't tokenized consistently.

4. Non-English languages get more tokens per word: "hello" is 1 token, but the Telugu equivalent might be 5+ tokens. This means non-English text uses more of the context window and is processed less efficiently.

5. Code indentation: spaces and tabs tokenize differently. "    " (4 spaces) might be one token, but "   " (3 spaces) might be different tokens.

6. New words: a brand new word the tokenizer has never seen gets broken into small pieces, making it harder for the model to understand.

Telugu example: Try tokenizing "karthik" vs "Karthik" vs "KARTHIK" in GPT-2's tokenizer. They all produce different token sequences. The model has to learn that they refer to the same thing.


## SentencePiece vs tiktoken

Two popular tokenizer implementations:

tiktoken (OpenAI): Used by GPT models. Runs BPE on UTF-8 bytes. Fast, clean implementation.

SentencePiece (Google): Used by LLaMA, Mistral, etc. Can run BPE on Unicode code points directly (not bytes). Has more features but more complex.

Key difference: SentencePiece can handle the raw Unicode code points, while tiktoken always goes through UTF-8 bytes first. For most practical purposes, the results are similar.


## Training Your Own Tokenizer

When to train a custom tokenizer:
- Domain-specific text (medical, legal, code)
- Non-English languages (Telugu text would benefit from a tokenizer trained on Telugu)
- Mixed-language applications

Steps:
1. Collect a large corpus of text in your domain
2. Run BPE training on it
3. Choose vocabulary size based on your needs
4. Save the merges file
5. Use it for encoding/decoding

```python
# Simple training loop
def train_bpe(text, vocab_size):
    tokens = list(text.encode("utf-8"))
    num_merges = vocab_size - 256
    merges = {}
    
    for i in range(num_merges):
        stats = get_stats(tokens)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        idx = 256 + i
        tokens = merge(tokens, pair, idx)
        merges[pair] = idx
    
    return merges
```


## Tokenization and Model Performance

The tokenizer is trained SEPARATELY from the model. Once trained, it's frozen. The model then learns to work with whatever tokens the tokenizer produces.

A bad tokenizer can cripple a good model:
- If common patterns are split across tokens, the model wastes capacity learning to reassemble them
- If the vocabulary is too small, sequences are too long for the context window
- If the vocabulary is too large, rare tokens don't get enough training signal

This is why companies spend significant effort on tokenizer design. It's not glamorous but it's foundational.


## The Embedding Table Connection

Remember from Video 3: the embedding table has one row per token. If vocab_size = 50,257, the embedding table has 50,257 rows.

Each row is a learned vector (e.g., 768-dimensional for GPT-2). The total embedding table size = vocab_size * embedding_dim.

For GPT-2: 50,257 * 768 = 38.6M parameters just for the embedding table. That's a significant chunk of the model.

The output layer (lm_head) also has vocab_size columns, adding another 38.6M parameters. Some models tie these two matrices (share weights) to save parameters.


## Key Takeaways from Video 8

1. Tokenization converts text to numbers, it's the bridge between human language and neural networks
2. BPE iteratively merges the most frequent pairs of tokens
3. Modern tokenizers work at the byte level (UTF-8), handling any language
4. Regex pre-splitting prevents merges across word boundaries
5. Vocabulary size is a tradeoff between sequence length and embedding table size
6. Tokenization causes many LLM quirks (bad at math, worse at non-English, sensitive to formatting)
7. Special tokens are manually added for structure (end of text, padding, etc.)
8. The tokenizer is trained separately from the model and frozen before model training

## Terms You Must Know Cold

- Tokenization: converting text to a sequence of integer token IDs
- Token: a unit of text (can be a character, subword, or word)
- Byte Pair Encoding (BPE): iterative merging algorithm for building a tokenizer
- Vocabulary: the set of all tokens the model knows
- Vocabulary size: total number of unique tokens
- Subword tokenization: breaking words into smaller meaningful pieces
- UTF-8: variable-length encoding for Unicode characters (1-4 bytes per character)
- tiktoken: OpenAI's fast BPE tokenizer library
- SentencePiece: Google's tokenizer library used by LLaMA and others
- Merge: combining two tokens into one new token in BPE
- Special token: manually added token for structural purposes (end of text, etc.)
- Embedding table: lookup table mapping token IDs to vectors
- Context window: maximum number of tokens the model can process at once
- Regex pre-tokenization: splitting text into chunks before applying BPE
