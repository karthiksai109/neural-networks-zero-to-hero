# Video 3: Makemore Part 2 - MLP (Multi-Layer Perceptron)

Source: https://youtu.be/TCH_1BHY58I

This video implements the famous Bengio et al. 2003 paper "A Neural Probabilistic Language Model". We go from bigrams (1 character context) to using multiple characters as context.


## Why Move Beyond Bigrams?

Bigrams only look at 1 previous character. That's not enough context.

If the current character is "a", bigram has no idea if we're in the middle of "karthik" or "apple" or "banana". But if we could see the last 3 characters "rth", we'd know we're probably building "karthik".

More context = better predictions. But the counting approach explodes: for context of 3 characters, we'd need a 27^3 = 19,683 row table. For context of 10, that's 27^10 which is impossible.

Neural networks solve this with embeddings.


## What is an Embedding?

An embedding is a learned vector representation of a discrete item (like a character or word).

Instead of one-hot (27-dimensional, sparse, wasteful), we represent each character as a small dense vector, say 2-dimensional or 10-dimensional.

```python
C = torch.randn((27, 2))  # embedding table: 27 characters, each gets a 2D vector
```

To get the embedding for character index 5: C[5] gives a 2-element vector.

Telugu analogy: Instead of describing a person with 27 yes/no questions (one-hot), you describe them with 2 numbers: height and weight. Much more compact, and similar people have similar numbers.

The key insight: these embeddings are LEARNED. The network figures out the best way to represent each character during training. Characters that behave similarly end up with similar embeddings.


## Embedding Lookup

```python
# If our context is [5, 13, 1] (three character indices)
emb = C[torch.tensor([5, 13, 1])]  # shape: (3, 2)
```

This gives us a 3x2 matrix. Each row is the 2D embedding of one context character.

We then flatten this into a single vector: [emb_char1_dim1, emb_char1_dim2, emb_char2_dim1, emb_char2_dim2, emb_char3_dim1, emb_char3_dim2]

This 6-dimensional vector is the input to our neural network.

```python
emb = C[X]  # X is (N, block_size), emb is (N, block_size, embed_dim)
emb_flat = emb.view(emb.shape[0], -1)  # flatten to (N, block_size * embed_dim)
```


## The view() Function

view() reshapes a tensor without changing its data. It just changes how you interpret the same block of memory.

```python
a = torch.tensor([[1, 2], [3, 4], [5, 6]])  # shape (3, 2)
b = a.view(6)      # [1, 2, 3, 4, 5, 6], shape (6,)
c = a.view(2, 3)   # [[1, 2, 3], [4, 5, 6]], shape (2, 3)
```

The -1 in view means "figure out this dimension automatically":
```python
a.view(-1)     # flatten to 1D
a.view(3, -1)  # 3 rows, auto-compute columns
```

This is used constantly in PyTorch. Master it.


## Block Size (Context Length)

block_size = how many previous characters the model looks at.

block_size=3 means the model sees the last 3 characters to predict the next one.

Building the dataset:
```python
block_size = 3
X, Y = [], []

for word in words:
    context = [0] * block_size  # start with all padding
    for ch in word + '.':
        ix = char_to_index[ch]
        X.append(context)
        Y.append(ix)
        context = context[1:] + [ix]  # slide the window
```

For the word "emma":
- Context [...] -> predict 'e'
- Context [..e] -> predict 'm'
- Context [.em] -> predict 'm'
- Context [emm] -> predict 'a'
- Context [mma] -> predict '.'


## The MLP Architecture

```
Input: context characters (e.g., 3 characters)
   |
   v
Embedding lookup: each char -> 2D vector, concatenate -> 6D
   |
   v
Hidden layer: 6D -> 100D (with tanh activation)
   |
   v
Output layer: 100D -> 27D (logits for each possible next character)
   |
   v
Softmax -> probabilities
```

In code:
```python
C = torch.randn((27, 2))                    # embedding table
W1 = torch.randn((block_size * 2, 100))     # hidden layer weights
b1 = torch.randn(100)                        # hidden layer bias
W2 = torch.randn((100, 27))                  # output layer weights
b2 = torch.randn(27)                         # output layer bias

parameters = [C, W1, b1, W2, b2]
for p in parameters:
    p.requires_grad = True
```

Forward pass:
```python
emb = C[X]                              # (N, 3, 2)
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)  # (N, 100)
logits = h @ W2 + b2                    # (N, 27)
loss = F.cross_entropy(logits, Y)
```


## Why tanh Activation?

tanh squishes any number to the range [-1, 1].

Without activation functions, stacking layers is pointless. Linear(Linear(x)) = Linear(x). You can't learn complex patterns with just linear operations.

tanh (and other activations) introduce non-linearity, which lets the network learn curved, complex decision boundaries.

Other activations: ReLU (max(0, x)), sigmoid (0 to 1), GELU (used in modern transformers).


## Mini-Batch Training

With 200,000+ training examples, computing loss on ALL of them every step is slow.

Solution: randomly pick a small batch (e.g., 32 examples) each step.

```python
ix = torch.randint(0, X.shape[0], (32,))  # random indices
emb = C[X[ix]]  # only embed the batch
# ... rest of forward pass on batch only
```

This is called stochastic gradient descent (SGD). The gradient from a mini-batch is a noisy estimate of the true gradient, but it's much faster to compute. Over many steps, the noise averages out.

Telugu analogy: Instead of tasting every single dish in a buffet to rate the restaurant (slow), you taste 5 random dishes (fast). Your rating won't be perfect, but it'll be close enough, and you can taste more restaurants this way.


## Learning Rate

The learning rate controls how big each parameter update step is.

Too high: loss jumps around wildly, might diverge to infinity
Too low: loss decreases very slowly, training takes forever
Just right: loss decreases steadily

Karpathy's approach to finding a good learning rate:
```python
lre = torch.linspace(-3, 0, 1000)  # exponents from -3 to 0
lrs = 10**lre  # learning rates from 0.001 to 1.0

# Try each learning rate for one step, record the loss
# Plot loss vs learning rate
# Pick the rate where loss decreases fastest (steepest part of the curve)
```

Common strategy: start with a higher learning rate (e.g., 0.1), then decay it as training progresses (e.g., to 0.01 in later steps).

```python
for i in range(200000):
    # ... forward pass, backward pass ...
    lr = 0.1 if i < 100000 else 0.01
    for p in parameters:
        p.data -= lr * p.grad
```


## Train/Validation/Test Split

CRITICAL concept. Never evaluate your model on the same data it trained on.

Split your data:
- Training set (80%): model learns from this
- Validation set (10%): used to tune hyperparameters (learning rate, hidden size, etc.)
- Test set (10%): final evaluation, touch this ONLY once at the very end

```python
import random
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))
train_words = words[:n1]
val_words = words[n1:n2]
test_words = words[n2:]
```

If training loss is low but validation loss is high, you're overfitting (memorizing training data instead of learning general patterns).

Telugu analogy: Studying only previous year question papers (training data) and scoring well on them doesn't mean you'll do well on the actual exam (test data). You need to test yourself on questions you haven't seen before.


## Overfitting vs Underfitting

Underfitting: model is too simple, can't capture the patterns. Both training and validation loss are high.
Fix: bigger model, more layers, more neurons, train longer.

Overfitting: model memorized training data, doesn't generalize. Training loss is low, validation loss is high.
Fix: more training data, regularization, smaller model, dropout.

The sweet spot is in between. You want the model complex enough to learn the patterns but not so complex that it memorizes noise.


## Hyperparameters

Things YOU choose (not learned by the model):
- Embedding dimension (2, 10, 50?)
- Hidden layer size (100, 200, 300?)
- Number of hidden layers (1, 2, 3?)
- Block size / context length (3, 5, 8?)
- Learning rate (0.1, 0.01, 0.001?)
- Batch size (32, 64, 128?)
- Number of training steps

These are tuned using the validation set. Try different values, pick whatever gives the lowest validation loss.


## Visualizing Embeddings

With 2D embeddings, you can plot them and see which characters the model considers similar.

Characters that appear in similar contexts end up close together in embedding space. Vowels might cluster together. Consonants that sound similar might be near each other.

This is a powerful concept that scales to words (Word2Vec) and sentences (BERT embeddings).


## Key Takeaways from Video 3

1. Embeddings are learned dense representations of discrete items
2. More context (larger block_size) = better predictions but more parameters
3. MLP = embeddings + hidden layers + output layer
4. Mini-batch SGD is how we train efficiently on large datasets
5. Learning rate is the most important hyperparameter to get right
6. Always split data into train/val/test
7. Overfitting = memorizing, underfitting = too simple
8. Hyperparameters are tuned on validation set, never on test set

## Terms You Must Know Cold

- Embedding: learned vector representation of a discrete item
- Embedding table/matrix: lookup table mapping indices to vectors
- Block size: number of context tokens the model sees
- Hidden layer: intermediate layer between input and output
- Mini-batch: small random subset of training data used per step
- Stochastic Gradient Descent (SGD): gradient descent with mini-batches
- Learning rate: step size for parameter updates
- Learning rate decay: reducing learning rate during training
- Hyperparameter: setting chosen by the developer, not learned
- Train/val/test split: dividing data for proper evaluation
- Overfitting: model memorizes training data, fails on new data
- Underfitting: model too simple to capture patterns
- F.cross_entropy: PyTorch's combined softmax + NLL loss function
