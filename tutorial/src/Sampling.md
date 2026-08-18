Sampling: Convert the model's next-token scores into probabilities → control randomness → choose the next token.

The model produces:

logits
 ↓
softmax
 ↓
probabilities

Temperature

Controls how random the distribution is.

low temperature  → more predictable
high temperature → more random

Typical:

T = 0.2 → conservative
T = 0.7 → balanced
T = 1.0 → original distribution

Top-k

Keep only the k most likely tokens:

100 possible tokens
        ↓
top-k = 10
        ↓
only 10 candidates remain

Top-p (nucleus sampling)

Keep the smallest group of tokens whose combined probability reaches p.

For example:

top-p = 0.9

Keep candidates whose cumulative probability reaches 90%, and discard the rest.

So generation becomes:

logits
  ↓
temperature
  ↓
top-k / top-p
  ↓
probabilities
  ↓
sample token
  ↓
append token
  ↓
repeat