# Neural Networks: Zero to Hero

My personal deep dive into neural networks following Andrej Karpathy's YouTube series. Built every concept from scratch, wrote detailed notes with real world examples, and implemented the code to solidify understanding.

This isn't just watching videos and moving on. Every concept is broken down, every term is explained with practical examples, and every piece of code is understood line by line.


## What's Covered

The series goes from basic derivatives all the way to building GPT from scratch. Here's what I worked through:

1. **Micrograd** - Built an autograd engine from scratch. Backpropagation, computational graphs, chain rule, neurons, layers, and training loops. Everything starts here.

2. **Bigram Language Model** - Character-level language modeling. Counting approach vs neural network approach. Softmax, cross-entropy, negative log likelihood.

3. **MLP Language Model** - Embeddings, multi-character context, mini-batch SGD, learning rate scheduling, train/val/test splits, hyperparameter tuning.

4. **Activations and BatchNorm** - Why deep networks fail to train. Vanishing/exploding gradients, weight initialization (Kaiming, Xavier), Batch Normalization internals, activation distribution analysis.

5. **Manual Backpropagation** - Derived and implemented gradients by hand for every operation in the MLP including BatchNorm. No autograd, just math and code.

6. **WaveNet Architecture** - Hierarchical sequence processing, dilated convolutions, tensor internals (storage, strides, contiguous memory), building a mini PyTorch nn.Module system.

7. **GPT from Scratch** - Self-attention, multi-head attention, feed-forward networks, residual connections, LayerNorm, positional embeddings, dropout, the full Transformer architecture.

8. **BPE Tokenizer** - Byte Pair Encoding from scratch. UTF-8 encoding, regex pre-tokenization, vocabulary size tradeoffs, special tokens, tiktoken vs SentencePiece.


## Repo Structure

```
notes/
  00-master-cheatsheet.md    # every concept and term in one place, interview ready
  01-micrograd-backpropagation.md
  02-makemore-bigram.md
  03-makemore-mlp.md
  04-makemore-activations-batchnorm.md
  05-makemore-backprop-ninja.md
  06-makemore-wavenet.md
  07-building-gpt.md
  08-gpt-tokenizer.md
CLOUD.md                     # deployment and setup notes
requirements.txt             # python dependencies
```


## How to Use These Notes

Each note file covers one video from the series. They include:
- Concept explanations with real world analogies
- Code snippets with line by line breakdowns
- "Terms You Must Know Cold" section at the end of each file
- Common interview questions and answers in the master cheatsheet

The master cheatsheet (00-master-cheatsheet.md) is a single file reference for every concept across all 8 videos. Good for quick revision before interviews.


## Tech Stack

- Python 3.10+
- PyTorch
- Jupyter Notebooks
- matplotlib


## Setup

```bash
git clone https://github.com/karthiksai109/neural-networks-zero-to-hero.git
cd neural-networks-zero-to-hero
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```


## Source

All notes are based on Andrej Karpathy's Neural Networks: Zero to Hero series:
https://karpathy.ai/zero-to-hero.html
