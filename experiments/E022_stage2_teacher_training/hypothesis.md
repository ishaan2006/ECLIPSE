# E022 hypothesis: Stage 2 teacher (4.2M parameters, TinyStories, PyTorch MPS)

Written before the run (manual 10.2).

Setup: dim 256, 6 layers, 8 heads, 2 KV heads, hidden 640, vocabulary 1024, sequence 256, tied embeddings.
Training: 30,000 iterations, batch 32 windows of 256 tokens (about 245 million tokens, about 0.37 of one epoch),
AdamW peak learning rate 1e-3, cosine to 1e-4, 200 warm-up iterations, weight decay 0.1, gradient clip 1.0.

Predictions:
1. Validation loss (mean cross entropy in nats over 20 fixed windows of 32 x 256 tokens) falls below 2.0 by the end.
   FALSIFIED if the final validation loss is 2.0 or higher.
2. Validation loss at iteration 1000 is above 3.0 (the curve starts high).
3. Validation loss is within 0.15 nats of the training loss at the end (no large overfitting over 0.37 epoch).
4. Wall time for the full run is between 2 and 4 hours on the Mac (measured: about 0.34 s per iteration at batch 32).
