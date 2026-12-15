# Custom-Multi-Head-Attention-for-Neural-Machine-Translation

English-to-Spanish Transformer with a Custom Multi-Head Attention Layer

A sequence-to-sequence Transformer for English-to-Spanish neural machine translation, built in Keras. The project implements **multi-head attention from scratch**, following *Attention Is All You Need* (Vaswani et al., 2017), and compares it against Keras's built-in `MultiHeadAttention` layer. It also visualises the encoder's self-attention scores as heatmaps to see how tokens attend to each other.

## Contents

| File | Description |
|---|---|
| [`built_in_multihead_attention.ipynb`](built_in_multihead_attention.ipynb) | Baseline Transformer using `keras.layers.MultiHeadAttention` |
| [`customised_multihead_attention.ipynb`](customised_multihead_attention.ipynb) | Same Transformer with a hand-written `CustomMultiHeadAttention` layer, plus the attention heatmap |
| `attention_heatmap.png` | Heatmap saved by the custom notebook when it runs |

## What the project does

1. **Baseline:** trains an encoder-decoder Transformer with the built-in Keras attention layer.
2. **Custom layer:** replaces it with `CustomMultiHeadAttention`, written from scratch. It has the Q/K/V and output projections as explicit weight matrices, head splitting, scaled dot-product attention with masking, and head concatenation.
3. **Comparison:** trains both models with identical data, hyperparameters and training setup, and compares their accuracy and loss.
4. **Visualisation:** extracts the attention weights from the custom encoder layer and plots them as a heatmap for any input sentence and attention head.

## Model and data

**Dataset:** the English-Spanish sentence pairs from [Anki / Tatoeba](http://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip) (118,964 pairs). Each notebook downloads it automatically. The project uses a random 50% subset (59,482 pairs), split 70% train / 15% validation / 15% test.

**Preprocessing:** `TextVectorization` layers, with vocabularies built on the training split only. Spanish targets are wrapped in `[start]` and `[end]` tokens, and teacher forcing is used during training.

| Setting | Value |
|---|---|
| Vocabulary size | 15,000 |
| Sequence length | 20 |
| Embedding dimension | 256 |
| Feed-forward (latent) dimension | 2048 |
| Attention heads | 8 |
| Batch size | 64 |
| Epochs | 10 |
| Optimizer | RMSprop |
| Loss | Sparse categorical cross-entropy (padding ignored) |
| Decoder dropout | 0.5 |

**Architecture:** learned token + position embeddings, one Transformer encoder block, one Transformer decoder block (masked self-attention, cross-attention, feed-forward), each with residual connections and layer normalisation, followed by a softmax over the vocabulary. Inference uses greedy autoregressive decoding.

## Results

Metrics after 10 epochs (one run each):

| Epoch | Model | Train acc. | Train loss | Val. acc. | Val. loss |
|---|---|---|---|---|---|
| 1 | Built-in | 0.2688 | 4.9136 | 0.3883 | 3.6374 |
| 1 | Custom | 0.3040 | 4.6932 | 0.4050 | 3.5158 |
| 5 | Built-in | 0.5525 | 2.3404 | 0.5378 | 2.4257 |
| 5 | Custom | 0.5721 | 2.1958 | 0.5356 | 2.5023 |
| 10 | Built-in | 0.6167 | 1.8713 | 0.5517 | 2.4627 |
| 10 | Custom | 0.6328 | 1.7736 | 0.5499 | 2.5844 |

- Both versions learn steadily, and the custom layer reaches slightly better **training** accuracy and loss (0.6328 / 1.7736 vs. 0.6167 / 1.8713).
- On **validation** data the two are essentially tied in accuracy (0.5499 vs. 0.5517), and the custom model has a somewhat higher validation loss (2.58 vs. 2.46). The custom model's training advantage therefore does not clearly carry over to unseen data.
- Validation loss flattens after about epoch 5 in both runs, so the models are starting to overfit.

### Notes on the comparison

- The two models are not parameter-matched. The built-in layer is configured with `key_dim=256` per head (19.96M parameters in total), whereas the custom layer splits the 256-dimensional embedding across 8 heads of 32 dimensions each (14.44M parameters).
- In the custom decoder, padding masks are not applied to the attention layers (only the causal mask is). This is a simplification compared with the built-in version, which passes padding masks.
- Results come from a single run per model, so small differences should not be over-interpreted.

### Attention visualisation

`plot_attention_heatmap(sentence, transformer, eng_vectorization, head=0)` plots the encoder self-attention matrix for one head. For the sentence *"Tom didn't say anything."*, every token attends most to the final word ("anything") and "tom" attends least to itself. The weights are all close to 0.05 (uniform over 20 positions), so the model has not learned strong, interpretable word relationships. More training or a larger model would likely be needed.

![Encoder self-attention heatmap](attention_heatmap.png)

### Translation quality

Sample translations are printed at the end of each notebook. After 10 epochs the output is often correct for short, simple sentences ("la respuesta es sí", "estoy bastante cansado") but breaks down on longer or rarer ones, with repeated words and `[UNK]` tokens.

## Getting started

### Requirements

- Python 3.9+
- `tensorflow`, `keras` (3.x), `numpy`, `matplotlib`, plus Jupyter

```bash
pip install tensorflow keras numpy matplotlib jupyter
```

The custom notebook's first cell installs the dependencies itself.

### Run

```bash
git clone <your-repo-url>
cd <your-repo-name>
jupyter notebook
```

Open either notebook and run the cells from top to bottom. A GPU is strongly recommended: the saved runs took roughly 15 to 35 minutes per epoch, and 10 epochs is a long run on CPU.

### Use the custom attention layer

```python
attn = CustomMultiHeadAttention(embed_dim=256, num_heads=8)
output = attn(query=x, value=x, key=x)                                  # (batch, seq_len, 256)
output, weights = attn(query=x, value=x, key=x, return_attention_scores=True)
# weights: (batch, num_heads, seq_len, seq_len)
```

## Ideas for future work

- Match parameter counts between the built-in and custom layers for a fairer comparison
- Add padding masks to the custom decoder attention
- Stack more encoder/decoder layers, train longer, and use the full dataset
- Add a BLEU score evaluation on the held-out test set
- Plot decoder self-attention and cross-attention as well

## Reference

Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS. https://arxiv.org/abs/1706.03762

## License

Add a license of your choice here (for example MIT).
