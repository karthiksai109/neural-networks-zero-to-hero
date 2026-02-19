# Neural Networks Master Cheat Sheet

Every concept, term, and idea from Andrej Karpathy's "Neural Networks: Zero to Hero" series in one place. If someone asks you anything about neural networks, the answer is here.


## The Big Picture

A neural network is a mathematical function with tunable parameters. You show it examples (training data), it makes predictions, you tell it how wrong it was (loss), and it adjusts its parameters to be less wrong (gradient descent). Repeat millions of times.

That's it. Everything else is details about how to do this better, faster, and at scale.


## Core Math Concepts

Derivative: how much the output changes when you nudge an input. If f(x) = x^2, then f'(x) = 2x. At x=3, the derivative is 6, meaning a tiny increase in x increases f(x) by about 6 times that tiny amount.

Gradient: vector of all partial derivatives. Points in the direction of steepest increase. We go in the OPPOSITE direction to minimize loss.

Chain rule: if y = f(g(x)), then dy/dx = f'(g(x)) * g'(x). This is the mathematical foundation of backpropagation. Without this, deep learning doesn't exist.

Matrix multiplication: if C = A @ B, then in the backward pass dA = dC @ B.T and dB = A.T @ dC. This pattern appears in every single layer.

Softmax: converts raw scores (logits) to probabilities. softmax(x_i) = exp(x_i) / sum(exp(x_j)). Always positive, always sums to 1.

Cross-entropy loss: -log(probability assigned to the correct class). If the model is confident and correct, loss is low. If confident and wrong, loss is very high.


## Neural Network Building Blocks

Neuron: output = activation(sum of (weight * input) + bias). The fundamental unit.

Layer: multiple neurons processing the same input with different weights.

MLP (Multi-Layer Perceptron): stack of layers. Each layer's output feeds into the next layer's input.

Activation functions:
- tanh: squishes to [-1, 1]. Gradient = 1 - tanh(x)^2. Can saturate.
- ReLU: max(0, x). Gradient = 1 if x > 0, else 0. Can die (stuck at 0).
- Sigmoid: squishes to [0, 1]. Gradient = sigmoid(x) * (1 - sigmoid(x)). Can saturate.
- GELU: smooth approximation of ReLU. Used in modern transformers.

Weight initialization:
- Xavier/Glorot: scale by sqrt(1/fan_in). Good for tanh/sigmoid.
- Kaiming/He: scale by sqrt(2/fan_in). Good for ReLU.
- Rule of thumb: initial loss should be -log(1/num_classes) for classification.


## Training Concepts

Forward pass: input goes through the network, produces output and loss.

Backward pass (backpropagation): chain rule applied from loss back through every operation to compute gradients for all parameters.

Gradient descent: update each parameter by subtracting learning_rate * gradient.

Stochastic Gradient Descent (SGD): gradient descent on random mini-batches instead of the full dataset. Faster per step, noisier but works.

Adam/AdamW: adaptive optimizer that maintains per-parameter learning rates using gradient history. Standard for transformers.

Learning rate: step size for updates. Most important hyperparameter. Too high = diverge. Too low = slow. Common to decay during training.

Batch size: number of examples per training step. Larger = more stable gradients, slower per step. Smaller = noisier, faster per step.

Epoch: one complete pass through all training data.

Overfitting: model memorizes training data, fails on new data. Training loss low, validation loss high.

Underfitting: model too simple to learn patterns. Both losses high.

Regularization: techniques to prevent overfitting.
- Weight decay / L2: penalize large weights. loss += lambda * sum(w^2)
- Dropout: randomly zero out neurons during training. Forces redundancy.
- Data augmentation: create more training examples by modifying existing ones.

Train/validation/test split: train on 80%, tune hyperparameters on 10% (validation), final evaluation on 10% (test). NEVER tune on test set.


## Normalization Techniques

Batch Normalization (BatchNorm):
- Normalize across the batch dimension (per feature)
- mean and std computed per mini-batch during training
- Running mean/std used during inference
- Has learnable gamma (scale) and beta (shift)
- Reduces sensitivity to initialization
- Acts as slight regularizer
- Different behavior in train vs eval mode (common bug source)

Layer Normalization (LayerNorm):
- Normalize across the feature dimension (per example)
- No difference between train and eval
- Works with any batch size (even 1)
- Standard in transformers


## Embeddings

Embedding: a learned dense vector representation of a discrete item (character, word, token).

Embedding table: matrix of shape (vocab_size, embedding_dim). Row i is the embedding for token i.

Lookup: embedding[token_id] selects a row. This is equivalent to one-hot @ embedding_matrix but much faster.

Similar items end up with similar embeddings. The network learns this automatically.


## Language Modeling

Language model: predicts the next token given previous tokens. P(next | context).

Bigram: simplest model, only looks at previous 1 token.

N-gram: looks at previous N-1 tokens.

Autoregressive: generates one token at a time, left to right. Each generated token becomes part of the context for the next.

Perplexity: exp(average cross-entropy loss). Lower = better. Perplexity of 10 means the model is as confused as if it had to choose uniformly among 10 options.

Temperature: divide logits by temperature before softmax. T > 1 = more random. T < 1 = more focused. T = 0 = always pick the most likely.

Top-k sampling: only consider the k most likely next tokens. Prevents rare garbage tokens from being selected.

Top-p (nucleus) sampling: only consider tokens whose cumulative probability exceeds p. Adaptive version of top-k.


## The Transformer Architecture

Self-attention: mechanism where each token computes how much to attend to every other token.

Query (Q): "what am I looking for?" Projection of the token's embedding.
Key (K): "what do I contain?" Projection of the token's embedding.
Value (V): "what information do I provide?" Projection of the token's embedding.

Attention computation:
1. Compute scores: Q @ K.T / sqrt(d_k)
2. Apply causal mask (set future positions to -inf)
3. Softmax to get weights
4. Weighted sum of values: weights @ V

Why scale by sqrt(d_k)? To keep variance of scores around 1 regardless of dimension. Without scaling, large dimensions cause peaked softmax and vanishing gradients.

Causal mask: lower triangular matrix. Prevents token i from attending to tokens j > i. Essential for autoregressive generation.

Multi-head attention: run multiple attention heads in parallel with smaller dimensions, concatenate results. Different heads learn different attention patterns.

Feed-forward network (FFN): per-token MLP applied after attention. Typically expands to 4x the embedding dimension, applies activation, then compresses back.

Residual connection: x + layer(x). Enables gradient flow in deep networks. Used around both attention and FFN.

Layer normalization: applied before attention and before FFN (pre-norm formulation).

Positional encoding: added to token embeddings to give the model information about token order. Can be learned (GPT) or fixed sinusoidal (original Transformer).

Transformer block: LayerNorm -> Multi-Head Attention -> Residual -> LayerNorm -> FFN -> Residual

GPT architecture: Token embedding + Position embedding -> N Transformer blocks -> LayerNorm -> Linear head -> Logits


## Tokenization

Tokenization: converting raw text to a sequence of integer IDs.

Byte Pair Encoding (BPE): start with individual bytes (256 tokens), iteratively merge the most frequent pair until desired vocab size.

Vocabulary size tradeoff: small vocab = long sequences (expensive attention). Large vocab = short sequences but huge embedding table and rare tokens undertrained.

UTF-8: variable-length encoding. English = 1 byte/char. Telugu = 3 bytes/char. Emoji = 4 bytes/char.

Regex pre-tokenization: split text into chunks before BPE to prevent merges across word boundaries.

Special tokens: manually added tokens for structure (end of text, padding, etc.). Not created by BPE.

tiktoken: OpenAI's tokenizer. SentencePiece: Google's tokenizer (used by LLaMA, Mistral).

GPT-2 vocab: 50,257 tokens. GPT-4 vocab: ~100,000 tokens.


## Architecture Variants

Encoder-only (BERT): processes entire input bidirectionally. Good for classification, understanding.

Decoder-only (GPT): autoregressive, causal masking. Good for generation.

Encoder-decoder (T5, original Transformer): encoder processes input, decoder generates output attending to encoder. Good for translation, summarization.

WaveNet: hierarchical processing with dilated convolutions. Processes pairs of tokens, then pairs of pairs, etc. More parameter-efficient than flat MLP.


## Common Interview Questions and Answers

Q: What is backpropagation?
A: Systematic application of the chain rule backward through a computational graph to compute gradients of the loss with respect to all parameters.

Q: Why do we need non-linear activation functions?
A: Without them, any number of stacked linear layers is equivalent to a single linear layer. Non-linearity lets the network learn complex, curved decision boundaries.

Q: What's the difference between SGD and Adam?
A: SGD uses the same learning rate for all parameters. Adam adapts per-parameter learning rates using running averages of first and second moments of gradients. Adam converges faster for most problems.

Q: How does attention work?
A: Each token produces Q, K, V vectors. Attention score = Q dot K / sqrt(d). Softmax gives weights. Output = weighted sum of V. This lets each token gather information from relevant other tokens.

Q: Why do transformers need positional encoding?
A: Self-attention is permutation invariant. Without positional info, "cat sat mat" and "mat sat cat" would produce identical outputs. Positional encoding tells the model about token order.

Q: What is the vanishing gradient problem?
A: In deep networks, gradients can shrink exponentially as they propagate backward through layers (repeated multiplication by values < 1). Early layers barely learn. Fixed by residual connections, proper initialization, and normalization.

Q: What is dropout and why does it help?
A: Randomly zeroing activations during training. Forces the network to not rely on any single neuron, learning more robust features. Acts as regularization.

Q: What's the difference between BatchNorm and LayerNorm?
A: BatchNorm normalizes across the batch (per feature). LayerNorm normalizes across features (per example). LayerNorm is preferred in transformers because it doesn't depend on batch size and has no train/eval discrepancy.

Q: Why is tokenization important?
A: It determines how text is represented as numbers. Bad tokenization (too granular or too coarse) directly hurts model performance. It also affects how well the model handles different languages, numbers, and code.

Q: What makes GPT different from BERT?
A: GPT is decoder-only (autoregressive, causal masking, generates left to right). BERT is encoder-only (bidirectional, sees entire input, used for understanding/classification). GPT generates text, BERT understands text.

Q: How do you know if a model is overfitting?
A: Training loss keeps decreasing but validation loss starts increasing. The gap between training and validation loss grows. The model is memorizing training data instead of learning general patterns.

Q: What is the role of the learning rate?
A: Controls step size during gradient descent. Too high causes instability/divergence. Too low causes slow training. Often decayed during training (start high, end low). Most impactful hyperparameter.

Q: Explain the Transformer architecture in 30 seconds.
A: Input tokens get embedded and combined with positional info. Then they pass through N identical blocks. Each block has multi-head self-attention (tokens communicate) followed by a feed-forward network (tokens think individually). Residual connections and layer normalization keep training stable. Final linear layer projects to vocabulary size for next-token prediction.


## Quick Reference: PyTorch Operations

```python
# Tensor creation
x = torch.randn(3, 4)           # random normal, shape (3,4)
x = torch.zeros(3, 4)           # all zeros
x = torch.ones(3, 4)            # all ones
x = torch.arange(10)            # [0,1,2,...,9]
x = torch.tensor([1,2,3])       # from list

# Shape operations
x.view(2, 6)                    # reshape (must be contiguous)
x.reshape(2, 6)                 # reshape (always works, may copy)
x.squeeze()                     # remove dimensions of size 1
x.unsqueeze(0)                  # add dimension of size 1 at position 0
x.transpose(0, 1)               # swap dimensions
torch.cat([a, b], dim=0)        # concatenate along dimension
torch.stack([a, b], dim=0)      # stack (creates new dimension)

# Math
x @ y                           # matrix multiply
x * y                           # elementwise multiply
x.sum(dim=0)                    # sum along dimension
x.mean(dim=0)                   # mean along dimension
x.max(dim=0)                    # max along dimension
F.softmax(x, dim=-1)            # softmax
F.cross_entropy(logits, targets) # cross-entropy loss
torch.tanh(x)                   # tanh activation
F.relu(x)                       # ReLU activation

# Autograd
x.requires_grad = True          # track gradients
loss.backward()                 # compute all gradients
x.grad                          # access gradient
with torch.no_grad():           # disable gradient tracking
    pass

# Sampling
torch.multinomial(probs, 1)     # sample from distribution
torch.randint(0, 10, (5,))      # random integers

# Indexing
x[torch.arange(n), indices]     # fancy indexing (used in cross-entropy)
F.one_hot(x, num_classes=27)    # one-hot encoding
```


## The Complete Learning Path

Video 1 (Micrograd): Derivatives, chain rule, backpropagation, computational graphs, neurons, layers, MLP, loss, gradient descent. THE FOUNDATION.

Video 2 (Makemore Bigram): Language modeling, bigrams, counting approach, one-hot encoding, softmax, cross-entropy, negative log likelihood, regularization.

Video 3 (Makemore MLP): Embeddings, context windows, MLP architecture, mini-batch SGD, learning rate tuning, train/val/test split, overfitting, hyperparameters.

Video 4 (Activations & BatchNorm): Vanishing/exploding gradients, activation saturation, weight initialization (Kaiming, Xavier), BatchNorm, gradient flow analysis, dead neurons.

Video 5 (Backprop Ninja): Manual backpropagation through every operation, gradient checking, matrix multiply backward rules, BatchNorm backward, broadcasting backward.

Video 6 (WaveNet): Hierarchical processing, dilated convolutions, FlattenConsecutive, Sequential container, tensor internals (storage, strides, contiguous), nn.Module system.

Video 7 (Building GPT): Self-attention, Q/K/V, scaled dot-product, causal masking, multi-head attention, feed-forward, residual connections, LayerNorm, positional encoding, dropout, the complete GPT architecture, AdamW.

Video 8 (Tokenizer): BPE algorithm, byte-level tokenization, UTF-8, regex pre-tokenization, vocabulary size tradeoffs, special tokens, tiktoken, SentencePiece, tokenization artifacts.
