# Video 2: Makemore Part 1 - Bigram Character-Level Language Model

Source: https://youtu.be/PaCmpygFfXo

This video shifts from general neural networks to language modeling. You build a model that generates new words by learning patterns from existing words.


## What is a Language Model?

A language model predicts what comes next given what came before.

Your phone keyboard does this. You type "good" and it suggests "morning", "night", "job". That's a language model.

Telugu example: You type "naku" and your Telugu keyboard suggests "istam", "telsu", "kavali". It learned from millions of Telugu texts that these words commonly follow "naku".

A language model assigns probabilities to sequences. P("morning" | "good") = 0.4 means there's a 40% chance "morning" comes after "good".


## What is a Character-Level Model?

Instead of predicting whole words, we predict one character at a time.

Given "kar", predict the next character. Maybe "t" (kart -> karth -> karthik).

Why characters instead of words? Simpler vocabulary. English has only 26 letters + a few special characters. But there are hundreds of thousands of words. Starting with characters makes the problem manageable.


## What is a Bigram Model?

"Bi" = two, "gram" = unit. A bigram model looks at only the previous ONE character to predict the next.

Given just "k", what's the next character? Based on training data, maybe "a" is most likely, then "i", then "e".

It's the simplest possible language model. It has no memory beyond the last character.

Telugu analogy: Imagine someone asks you "the last letter of the word was 'ర', what's the next letter?" You'd guess based on common Telugu letter combinations. That's a bigram model.


## The Dataset

Karpathy uses a dataset of ~32,000 names. The model learns to generate new name-like words.

Special tokens:
- "." (or <S>, <E>) represents the start and end of a word
- So "emma" becomes ".emma." 
- The model learns that "." followed by "e" is common (many names start with e)
- And that "a" followed by "." is common (many names end with a)


## Counting Bigrams

The simplest approach: just count how many times each pair of characters appears.

```python
# Build a 27x27 count matrix (26 letters + 1 special token)
N = torch.zeros((27, 27), dtype=torch.int32)

for word in words:
    chs = ['.'] + list(word) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = char_to_index[ch1]
        ix2 = char_to_index[ch2]
        N[ix1, ix2] += 1
```

N[i][j] = how many times character j follows character i in the training data.


## Converting Counts to Probabilities

Divide each row by its sum to get probabilities:

```python
P = N.float()
P = P / P.sum(dim=1, keepdim=True)
```

Now P[i][j] = probability that character j comes after character i.

keepdim=True is important here. Without it, broadcasting would mess up the division. This is a common PyTorch gotcha.


## Sampling from the Model

To generate a new word:
1. Start with "."
2. Look up the probability row for "."
3. Sample a character based on those probabilities
4. Repeat until you sample "." again (end of word)

```python
ix = 0  # start token
word = []
while True:
    p = P[ix]
    ix = torch.multinomial(p, num_samples=1, replacement=True).item()
    if ix == 0:  # end token
        break
    word.append(index_to_char[ix])
print(''.join(word))
```

torch.multinomial samples from a probability distribution. If P = [0.6, 0.3, 0.1], it picks index 0 about 60% of the time, index 1 about 30%, index 2 about 10%.


## What is Likelihood?

Likelihood = probability of the training data under our model.

If our model says P("emma") = 0.001, and "emma" is in our training data, then the model assigns likelihood 0.001 to that example.

We want to MAXIMIZE the likelihood of the training data. A good model assigns high probability to real data.


## What is Log Likelihood?

Multiplying many small probabilities gives tiny numbers (numerical underflow). So we take the log.

log(a * b) = log(a) + log(b)

Instead of multiplying probabilities, we add log probabilities. Much more numerically stable.

Log likelihood is always negative (log of a number between 0 and 1 is negative). We want it to be as close to 0 as possible (meaning high probability).


## Negative Log Likelihood (NLL)

We negate the log likelihood so that:
- Lower = better (standard convention for loss functions)
- We can use gradient descent to minimize it

NLL = -1/N * sum(log(P(next_char | current_char))) for all bigrams in training data

This is our loss function. The entire goal of training is to minimize this number.

```python
log_likelihood = 0.0
n = 0
for word in words:
    chs = ['.'] + list(word) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        prob = P[char_to_index[ch1], char_to_index[ch2]]
        log_likelihood += torch.log(prob)
        n += 1
nll = -log_likelihood / n
```


## Model Smoothing

Problem: if a bigram never appears in training data, its count is 0, probability is 0, and log(0) = negative infinity. Model breaks.

Solution: add a small number to all counts before converting to probabilities.

```python
P = (N + 1).float()  # add 1 to all counts (Laplace smoothing)
P = P / P.sum(dim=1, keepdim=True)
```

This is called Laplace smoothing or add-one smoothing. It ensures no probability is exactly zero.

Telugu analogy: Even if you've never seen someone put ice cream on biryani, you don't say the probability is 0%. You say it's very unlikely but not impossible. That's smoothing.


## The Neural Network Approach

Now Karpathy rebuilds the same bigram model but using a neural network instead of counting.

Why? Because the counting approach doesn't scale. For trigrams (3 characters) you need a 27x27x27 table. For longer contexts, the table becomes impossibly large. Neural networks can handle this.


## One-Hot Encoding

To feed a character into a neural network, we convert it to a one-hot vector.

Character "a" (index 1) becomes [0, 1, 0, 0, ..., 0] (27-dimensional vector with 1 at position 1).

```python
import torch.nn.functional as F
xenc = F.one_hot(torch.tensor([5]), num_classes=27).float()
```

Why .float()? Because one_hot gives integers, but neural networks need floating point numbers for gradient computation.


## Single Layer Neural Network for Bigrams

The network has:
- Input: one-hot encoded current character (27 dimensions)
- Weight matrix W: 27x27 (learnable parameters)
- Output: 27 logits (one per possible next character)

```python
W = torch.randn((27, 27), requires_grad=True)

# Forward pass
xenc = F.one_hot(xs, num_classes=27).float()  # input encoding
logits = xenc @ W  # matrix multiply to get raw scores
```

Key insight: one-hot vector @ W just selects a row of W. So this is equivalent to a lookup table, but now it's differentiable and we can use gradient descent.


## Softmax

Logits are raw scores, they can be any number (positive, negative, large, small). We need to convert them to probabilities (positive, sum to 1).

Softmax does this:
1. Exponentiate: counts = exp(logits) -- makes everything positive
2. Normalize: probs = counts / counts.sum() -- makes them sum to 1

```python
counts = logits.exp()
probs = counts / counts.sum(dim=1, keepdim=True)
```

Why exp? Because exp is always positive, and it preserves ordering (larger logit = larger probability). It also has nice gradient properties.

This is called the softmax function. You'll see it everywhere in deep learning.


## Cross-Entropy Loss

For classification problems, cross-entropy loss is the standard.

For a single example where the correct class is index y:
loss = -log(probs[y])

This is exactly the negative log likelihood we computed earlier, but now computed from the neural network's output.

```python
loss = -probs[torch.arange(num_examples), ys].log().mean()
```

torch.arange(num_examples) creates [0, 1, 2, ..., n-1]. Combined with ys, this selects the probability the model assigned to the correct answer for each example.

PyTorch has this built in: F.cross_entropy(logits, targets) does softmax + negative log likelihood in one step, and it's numerically more stable.


## Regularization

Without regularization, the model can make weights very large to be very confident about training data, but this hurts on new data (overfitting).

Regularization adds a penalty for large weights:

```python
loss = nll + 0.01 * (W**2).mean()
```

The (W**2).mean() term pushes weights toward zero. The 0.01 controls how strong this push is.

Telugu analogy: It's like a rule that says "don't be too extreme in your opinions." A judge who gives everything either 0 or 10 is penalized. We want moderate, well-calibrated scores.


## Key Takeaways from Video 2

1. Language models predict the next token given context
2. Bigram = simplest language model, only looks at previous character
3. Can build with counting (explicit) or neural network (learned)
4. Both approaches give the same result, but neural networks scale better
5. Softmax converts raw scores to probabilities
6. Cross-entropy / negative log likelihood is the standard loss for classification
7. Regularization prevents overfitting by penalizing large weights
8. One-hot encoding is how we represent categorical data for neural networks

## Terms You Must Know Cold

- Language model: predicts next token given context
- Bigram: pair of consecutive tokens
- One-hot encoding: vector with 1 at the index of the token, 0 everywhere else
- Logits: raw unnormalized scores before softmax
- Softmax: converts logits to probabilities (exp then normalize)
- Cross-entropy loss: -log(probability of correct class)
- Negative log likelihood (NLL): average cross-entropy over dataset
- Laplace smoothing: adding counts to prevent zero probabilities
- Regularization: penalty term to prevent overfitting
- torch.multinomial: sampling from a probability distribution
- Broadcasting: PyTorch's automatic shape matching for operations
