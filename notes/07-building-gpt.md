# Video 7: Let's Build GPT From Scratch

Source: https://www.youtube.com/watch?v=kCc8FmEb1nY

This is the most important video in the series. Everything from Videos 1-6 comes together here. You build a GPT (Generative Pre-trained Transformer) from scratch. This is the architecture behind ChatGPT, Gemini, Claude, and every modern LLM.


## What is a Transformer?

The Transformer is a neural network architecture introduced in the paper "Attention Is All You Need" (Vaswani et al., 2017). It replaced RNNs and LSTMs as the dominant architecture for sequence processing.

Key idea: instead of processing sequences one element at a time (like RNNs), the Transformer processes ALL elements in parallel using a mechanism called self-attention.

Telugu analogy: Imagine reading a book. An RNN reads word by word, left to right, trying to remember everything. A Transformer is like having the entire page in front of you and being able to look at any word at any time. Much faster and better at capturing long-range connections.


## What is GPT?

GPT = Generative Pre-trained Transformer

- Generative: it generates text (predicts next token)
- Pre-trained: trained on massive amounts of text before being fine-tuned
- Transformer: uses the Transformer architecture

GPT is a decoder-only Transformer. It only generates text, it doesn't encode input separately (unlike the original Transformer which had both encoder and decoder).


## The Dataset: Shakespeare

Karpathy uses a small Shakespeare text dataset (~1MB). The model learns to generate Shakespeare-like text.

```python
with open('input.txt', 'r') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)  # ~65 unique characters
```

Character-level tokenization: each unique character gets an integer ID.

```python
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])
```


## Data Preparation: Chunks and Batches

We don't feed the entire text at once. We take random chunks of a fixed length (block_size).

```python
block_size = 8  # context length
batch_size = 4  # number of independent sequences processed in parallel

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y
```

For input "karthik is":
- x = "karthik " (8 chars)
- y = "arthik i" (next 8 chars, shifted by 1)

Each position in x predicts the corresponding position in y. So we get block_size training examples from each chunk.

At position 0: given "k", predict "a"
At position 1: given "ka", predict "r"
At position 2: given "kar", predict "t"
...and so on.

This is efficient because one chunk gives us multiple training examples.


## The Simplest Baseline: Bigram Model in Transformer Style

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
    
    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # (B, T, C)
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]  # last time step
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
```

This is just the bigram model from Video 2, but structured as a PyTorch module. Each token looks up its own row in the embedding table to predict the next token. No communication between positions.


## Self-Attention: The Core Innovation

The problem with the bigram model: tokens don't talk to each other. Position 5 has no idea what's at position 1.

Self-attention lets every token look at every other token and decide what's relevant.

Telugu analogy: You're in a classroom (the sequence). Without attention, each student only knows their own notes. With attention, each student can look at everyone else's notes and decide whose notes are most relevant to their current question.


## How Self-Attention Works

Each token produces three vectors:
- Query (Q): "what am I looking for?"
- Key (K): "what do I contain?"
- Value (V): "what information do I provide?"

Attention score between token i and token j = Q_i dot K_j

High score means token i finds token j relevant.

```python
# For each token, compute Q, K, V
head_size = 16
key = nn.Linear(n_embd, head_size, bias=False)
query = nn.Linear(n_embd, head_size, bias=False)
value = nn.Linear(n_embd, head_size, bias=False)

k = key(x)    # (B, T, head_size)
q = query(x)  # (B, T, head_size)
v = value(x)  # (B, T, head_size)

# Compute attention scores
wei = q @ k.transpose(-2, -1)  # (B, T, T)
```

The result is a TxT matrix where entry (i,j) is how much token i attends to token j.


## Scaled Attention

We divide by sqrt(head_size) to keep the variance of attention scores stable:

```python
wei = q @ k.transpose(-2, -1) * head_size**-0.5
```

Why? Without scaling, when head_size is large, the dot products become large, softmax becomes very peaked (one token gets all the attention), and gradients vanish.

With scaling, the variance of the dot products stays around 1 regardless of head_size.

This is the "scaled" in "scaled dot-product attention."


## Causal Masking (Autoregressive)

For language generation, token at position 5 should NOT be able to see tokens at positions 6, 7, 8 (the future). It can only attend to positions 1-5.

We enforce this with a mask:

```python
tril = torch.tril(torch.ones(T, T))  # lower triangular matrix
wei = wei.masked_fill(tril == 0, float('-inf'))  # future positions become -inf
wei = F.softmax(wei, dim=-1)  # -inf becomes 0 after softmax
```

After masking and softmax:
```
Position 1 attends to: [1, 0, 0, 0, 0]  (only itself)
Position 2 attends to: [0.4, 0.6, 0, 0, 0]  (itself and position 1)
Position 3 attends to: [0.2, 0.3, 0.5, 0, 0]  (positions 1-3)
...
```

This is what makes GPT "autoregressive" -- it generates left to right, never peeking at the future.


## Applying Attention

After computing attention weights, we use them to create a weighted combination of values:

```python
out = wei @ v  # (B, T, T) @ (B, T, head_size) = (B, T, head_size)
```

Each token's output is a weighted average of all (allowed) tokens' values, where the weights are the attention scores.

Token 5's output = 0.1 * v1 + 0.05 * v2 + 0.15 * v3 + 0.3 * v4 + 0.4 * v5

The network learns which tokens to pay attention to by learning the Q, K, V projection matrices.


## Complete Single-Head Attention

```python
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = wei @ v
        return out
```

register_buffer: stores the triangular mask as part of the model but NOT as a learnable parameter. It moves to GPU with the model but doesn't get gradients.


## Multi-Head Attention

Instead of one attention head with head_size=64, use 4 heads with head_size=16 each, then concatenate.

Why? Different heads can learn to attend to different things:
- Head 1 might learn to attend to the previous word
- Head 2 might learn to attend to the subject of the sentence
- Head 3 might learn to attend to punctuation
- Head 4 might learn to attend to similar words

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
```

The projection layer (self.proj) after concatenation lets the heads communicate and combine their findings.

Telugu analogy: Instead of one person reviewing your resume (single head), you have 4 reviewers. One checks your skills, one checks your experience, one checks your education, one checks your projects. Then they combine their reviews into one final assessment.


## Feed-Forward Network

After attention, each token passes through a small feed-forward network independently:

```python
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.net(x)
```

Attention is about communication between tokens. Feed-forward is about each token individually processing the information it gathered.

The inner dimension is 4x the embedding dimension (this is standard in transformers). It expands, applies non-linearity, then compresses back.

Telugu analogy: Attention is like a group discussion where everyone shares ideas. Feed-forward is like each person going home and thinking about what they heard individually.


## Residual Connections (Skip Connections)

Instead of x -> layer -> output, we do x -> layer -> output + x.

```python
x = x + self.attention(x)
x = x + self.feedforward(x)
```

Why? Residual connections solve the vanishing gradient problem in deep networks. The gradient can flow directly through the + operation, bypassing the layer entirely if needed.

Without residual connections, a 100-layer network would be nearly impossible to train. With them, gradients flow freely.

Think of it as a highway. The main road (residual connection) always lets traffic through. The layer is like a side street that can optionally add information.

This was introduced in the ResNet paper (He et al., 2015) and is used in virtually every modern deep network.


## Layer Normalization (LayerNorm)

Similar to BatchNorm but normalizes across features instead of across the batch.

BatchNorm: for each feature, normalize across all examples in the batch
LayerNorm: for each example, normalize across all features

```python
# BatchNorm: normalize columns (across batch)
# LayerNorm: normalize rows (across features)
```

Why LayerNorm instead of BatchNorm?
1. LayerNorm doesn't depend on batch size (works with batch_size=1)
2. No difference between training and inference (no running statistics needed)
3. Works better for sequence models

In the Transformer:
```python
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self, x):
        x = x + self.sa(self.ln1(x))    # pre-norm formulation
        x = x + self.ffwd(self.ln2(x))  # pre-norm formulation
        return x
```

Note: Karpathy uses "pre-norm" (normalize before the layer) instead of "post-norm" (normalize after). Pre-norm is more stable for training and is what modern transformers use.


## Positional Encoding

Self-attention is permutation invariant. It doesn't know the ORDER of tokens. "cat sat on mat" and "mat on sat cat" would produce the same attention scores.

We fix this by adding positional information:

```python
self.position_embedding_table = nn.Embedding(block_size, n_embd)

# In forward:
tok_emb = self.token_embedding_table(idx)      # (B, T, C)
pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, C)
x = tok_emb + pos_emb  # (B, T, C)
```

Each position (0, 1, 2, ..., T-1) gets its own learned embedding vector. This is added to the token embedding, so the network knows both WHAT the token is and WHERE it is.

The original Transformer paper used sinusoidal positional encodings (fixed, not learned). Modern models like GPT use learned positional embeddings.


## Dropout

Dropout randomly sets some activations to zero during training:

```python
self.dropout = nn.Dropout(0.2)  # 20% of values become 0
```

Why? It prevents co-adaptation. Neurons can't rely on specific other neurons being present, so they learn more robust features.

During inference, dropout is turned off (all neurons active), but values are scaled to compensate.

Telugu analogy: During cricket practice, the coach randomly removes players from the team. Each remaining player has to cover more ground and become more versatile. During the actual match, all players are present and the team is stronger because everyone can play multiple positions.


## The Complete GPT Model

```python
class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]  # crop to block_size
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
```

Architecture flow:
1. Token embedding + position embedding
2. N transformer blocks (each: LayerNorm -> MultiHead Attention -> residual -> LayerNorm -> FeedForward -> residual)
3. Final LayerNorm
4. Linear projection to vocabulary size
5. Cross-entropy loss against targets


## Hyperparameters for the Video's GPT

```python
batch_size = 64
block_size = 256
max_iters = 5000
learning_rate = 3e-4
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
```

This gives about 10M parameters. Real GPT-3 has 175B parameters. Same architecture, just scaled up massively.


## The AdamW Optimizer

Karpathy uses AdamW instead of plain SGD:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
```

Adam (Adaptive Moment Estimation) maintains per-parameter learning rates based on first and second moments of gradients. It's much better than plain SGD for transformers.

AdamW adds proper weight decay (L2 regularization) decoupled from the gradient update.

Why Adam works better:
- Different parameters might need different learning rates
- Adam adapts automatically
- It handles sparse gradients well
- It has momentum (uses history of gradients, not just current)


## The Training Loop

```python
for iter in range(max_iters):
    # Evaluate periodically
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    # Get batch
    xb, yb = get_batch('train')
    
    # Forward pass
    logits, loss = model(xb, yb)
    
    # Backward pass
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

set_to_none=True is slightly more efficient than setting gradients to zero. It deallocates the gradient tensor instead of filling it with zeros.


## estimate_loss: Proper Evaluation

```python
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
```

@torch.no_grad(): disables gradient computation during evaluation (saves memory and time).
model.eval(): switches dropout and batchnorm to inference mode.
model.train(): switches back to training mode.

We average loss over multiple batches (eval_iters) for a more stable estimate.


## Attention as Communication

Karpathy frames attention as a communication mechanism. Before attention, each token only knows about itself. After attention, each token has gathered information from other tokens.

The attention weights determine WHO each token listens to. The values determine WHAT information is communicated.

This is why transformers are so powerful: every token can directly communicate with every other token (within the context window). In RNNs, information from token 1 has to pass through every intermediate token to reach token 100, losing information along the way.


## Attention vs Convolution vs Recurrence

Recurrence (RNN/LSTM): processes sequence one step at a time. O(T) sequential steps. Information degrades over long distances.

Convolution (CNN/WaveNet): processes local windows in parallel. O(1) for local patterns, but needs many layers for long-range patterns.

Attention: every token attends to every other token directly. O(1) for any distance. But O(T^2) computation (every pair of tokens).

The T^2 cost is why transformers have a limited context window. Processing 1M tokens would require 1M x 1M = 1 trillion attention computations.


## Key Takeaways from Video 7

1. Transformer = self-attention + feed-forward + residual connections + layer norm
2. Self-attention: Q, K, V projections, scaled dot product, causal mask, softmax, weighted sum
3. Multi-head attention: multiple parallel attention heads, concatenated
4. Residual connections enable training of deep networks
5. LayerNorm normalizes per-example across features
6. Positional embeddings tell the model about token order
7. Dropout regularizes by randomly zeroing activations
8. GPT is a decoder-only transformer that generates text autoregressively
9. AdamW optimizer is standard for transformers
10. Same architecture scales from 10M to 175B+ parameters

## Terms You Must Know Cold

- Transformer: architecture based on self-attention
- Self-attention: mechanism where tokens attend to each other
- Query, Key, Value (Q, K, V): three projections in attention
- Scaled dot-product attention: Q @ K.T / sqrt(d_k), then softmax, then @ V
- Causal mask: prevents attending to future tokens
- Multi-head attention: multiple parallel attention heads
- Feed-forward network: per-token MLP after attention
- Residual connection / skip connection: x + layer(x)
- Layer Normalization: normalize across features per example
- Positional encoding/embedding: tells model about token positions
- Dropout: randomly zero activations during training
- Autoregressive: generates one token at a time, left to right
- Decoder-only: transformer without a separate encoder
- Context window / block size: maximum number of tokens the model can see
- AdamW: optimizer with adaptive learning rates and weight decay
- Pre-norm vs post-norm: where LayerNorm is placed relative to attention/FFN
- register_buffer: stores non-learnable tensors in the model
- nn.Module: PyTorch base class for all neural network modules
- Temperature: scaling logits before softmax to control randomness of generation
- Top-k sampling: only sample from the k most likely next tokens
