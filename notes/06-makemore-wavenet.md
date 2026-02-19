# Video 6: Makemore Part 5 - Building a WaveNet

Source: https://youtu.be/t3YJ5hKiMQ0

This video introduces hierarchical/dilated architectures. Instead of flattening all context characters into one big vector, we process them in a tree-like structure. This is the architecture behind DeepMind's WaveNet (2016), originally used for audio generation.


## The Problem with Flat Concatenation

In the MLP from Video 3, we concatenated all context embeddings into one flat vector:

[char1_emb, char2_emb, char3_emb, char4_emb] -> one big vector -> hidden layer

Problem: as context length grows, this vector gets huge. With 8 characters and 10-dim embeddings, the input is 80-dimensional. The first weight matrix becomes massive.

Also, the model treats position 1 and position 8 completely differently (different weights), even though the operation should be similar: "process a character."


## The WaveNet Idea: Hierarchical Processing

Instead of processing all characters at once, process them in pairs, then process those results in pairs, and so on.

```
Level 0: [c1] [c2] [c3] [c4] [c5] [c6] [c7] [c8]
Level 1: [c1,c2]   [c3,c4]   [c5,c6]   [c7,c8]
Level 2: [c1-c4]             [c5-c8]
Level 3: [c1-c8]
```

At each level, we concatenate pairs and pass through a linear layer + activation.

This is like a tournament bracket. First round: pairs compete. Second round: winners of pairs compete. Final: last two compete.

Telugu analogy: Instead of reading an entire paragraph at once (flat MLP), you read it sentence by sentence, summarize each sentence, then combine summaries. Much more manageable and structured.


## Implementation: The FlattenConsecutive Layer

Karpathy introduces a custom layer that groups consecutive elements:

```python
class FlattenConsecutive:
    def __init__(self, n):
        self.n = n
    
    def __call__(self, x):
        B, T, C = x.shape
        x = x.view(B, T // self.n, C * self.n)
        if x.shape[1] == 1:
            x = x.squeeze(1)
        return x
```

This takes a (B, T, C) tensor and groups every n consecutive elements:
- Input: (B, 8, 10) with n=2
- Output: (B, 4, 20) -- 8 positions become 4, each with doubled features

Apply this repeatedly:
- (B, 8, 10) -> FlattenConsecutive(2) -> (B, 4, 20)
- (B, 4, 20) -> Linear + BN + Tanh -> (B, 4, 100)
- (B, 4, 100) -> FlattenConsecutive(2) -> (B, 2, 200)
- (B, 2, 200) -> Linear + BN + Tanh -> (B, 2, 100)
- (B, 2, 100) -> FlattenConsecutive(2) -> (B, 1, 200) -> squeeze -> (B, 200)
- (B, 200) -> Linear -> (B, 27) logits


## The Sequential Container

Instead of writing the forward pass manually, use a container:

```python
class Sequential:
    def __init__(self, layers):
        self.layers = layers
    
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
```

This is exactly what PyTorch's nn.Sequential does. You define layers once, and the forward pass just chains them.


## Dilated Causal Convolutions (The Original WaveNet)

The original WaveNet paper uses dilated convolutions for audio:

```
Input:    x1  x2  x3  x4  x5  x6  x7  x8
Dilation 1: [x1,x2] [x2,x3] [x3,x4] [x4,x5] [x5,x6] [x6,x7] [x7,x8]
Dilation 2: [x1,x3] [x2,x4] [x3,x5] [x4,x6] [x5,x7] [x6,x8]
Dilation 4: [x1,x5] [x2,x6] [x3,x7] [x4,x8]
```

"Dilated" means the gap between elements increases at each level. This lets the network see a very large context with relatively few layers.

"Causal" means each output only depends on current and past inputs, never future inputs. This is essential for generation (you can't look at characters you haven't generated yet).

Karpathy's simplified version uses non-overlapping groups instead of sliding windows, but the hierarchical idea is the same.


## Why This Architecture is Better

1. Parameter sharing: the same linear layer processes all pairs at a given level. Position 1-2 and position 3-4 use the same weights.

2. Fewer parameters: instead of one huge matrix for the flat input, we have smaller matrices at each level.

3. Better gradient flow: information only needs to pass through log2(context_length) layers instead of being crammed through one.

4. Compositionality: the network naturally learns to compose local patterns into global patterns. Level 1 learns character pairs, Level 2 learns 4-character patterns, etc.


## BatchNorm in Higher Dimensions

When the input is 3D (B, T, C) instead of 2D (B, C), BatchNorm needs to normalize over both the batch AND the time dimensions:

```python
# For 2D input (B, C): normalize over dim=0
mean = x.mean(dim=0)

# For 3D input (B, T, C): normalize over dim=(0, 1)
mean = x.mean(dim=(0, 1))
```

The statistics are computed per-channel (per feature), but averaged over all positions and all examples in the batch.


## torch.Tensor Internals: Storage, Views, Strides

Karpathy goes deep into how PyTorch tensors work internally.

A tensor has:
- Storage: the actual data in memory (a flat 1D array)
- Shape: how we interpret the dimensions
- Stride: how many elements to skip to move one step in each dimension
- Offset: where in storage this tensor starts

```python
a = torch.arange(12).view(3, 4)
# Storage: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
# Shape: (3, 4)
# Stride: (4, 1) -- skip 4 elements to go to next row, 1 to go to next column
```

view() doesn't copy data. It just changes shape and stride. This is why it's free (O(1) operation).

But view() only works if the tensor is contiguous in memory. If not, you need .contiguous() first, which copies the data.

```python
a = torch.arange(12).view(3, 4)
b = a.T  # transpose, shape (4, 3), stride (1, 4) -- NOT contiguous
# b.view(12) would FAIL
b.contiguous().view(12)  # works, but copies data
```

Why does this matter? Because FlattenConsecutive uses view(), and understanding when view works vs when it doesn't prevents bugs.


## Torch.nn Module System

Karpathy builds a mini version of PyTorch's nn.Module:

```python
class Linear:
    def __init__(self, fan_in, fan_out, bias=True):
        self.weight = torch.randn((fan_in, fan_out)) / fan_in**0.5
        self.bias = torch.zeros(fan_out) if bias else None
    
    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out
    
    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])

class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)
    
    def __call__(self, x):
        if self.training:
            if x.ndim == 2:
                dim = 0
            elif x.ndim == 3:
                dim = (0, 1)
            xmean = x.mean(dim, keepdim=True)
            xvar = x.var(dim, keepdim=True)
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean.squeeze()
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar.squeeze()
        else:
            xmean = self.running_mean
            xvar = self.running_var
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        self.out = self.gamma * xhat + self.beta
        return self.out
    
    def parameters(self):
        return [self.gamma, self.beta]

class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out
    
    def parameters(self):
        return []
```

This is the foundation of how PyTorch's nn.Module works. Every layer stores its parameters and defines a forward pass.


## Putting It All Together

```python
model = Sequential([
    Embedding(vocab_size, n_embd),
    FlattenConsecutive(2), Linear(n_embd * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
    FlattenConsecutive(2), Linear(n_hidden * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
    FlattenConsecutive(2), Linear(n_hidden * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
    Linear(n_hidden, vocab_size),
])
```

This processes 8 characters hierarchically through 3 levels, each time halving the sequence length and doubling the features, then projecting to vocabulary size.


## Performance Comparison

- Bigram model: loss ~2.45
- MLP (flat): loss ~2.10
- WaveNet (hierarchical): loss ~2.02

The hierarchical model wins because it processes information more efficiently and has better inductive biases (the assumption that local patterns matter and should be composed hierarchically).


## Key Takeaways from Video 6

1. Flat concatenation doesn't scale well with context length
2. Hierarchical processing (WaveNet) is more parameter-efficient
3. FlattenConsecutive groups elements for tree-like processing
4. Dilated convolutions let networks see large contexts with few layers
5. view() is free but requires contiguous memory
6. Building your own nn.Module-like system teaches you how PyTorch works
7. The Sequential container chains layers automatically
8. BatchNorm in 3D normalizes over batch AND time dimensions

## Terms You Must Know Cold

- WaveNet: hierarchical neural network architecture by DeepMind
- Dilated convolution: convolution with increasing gaps between elements
- Causal: only depends on past and present, not future
- Hierarchical processing: tree-like structure, local to global
- FlattenConsecutive: groups n consecutive elements into one
- Sequential: container that chains layers
- Tensor storage: underlying flat memory array
- Stride: step size in each dimension to traverse the tensor
- Contiguous: tensor elements are in expected order in memory
- view vs reshape: view requires contiguous, reshape may copy
- Inductive bias: assumptions built into the architecture
