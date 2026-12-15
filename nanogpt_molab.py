import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # nanoGPT: building GPT from scratch

    A self-contained port of `nanogpt.py`, following Andrej Karpathy's
    "Let's build GPT: from scratch, in code, spelled out". It trains a character-level
    transformer on Tiny Shakespeare and then samples from it.

    The dataset (Tiny Shakespeare, from Karpathy's `char-rnn` repo on GitHub) is
    downloaded automatically the first time you run the data cell.

    **Runtime:** the default config is the one at the end of the video - a
    ~10M-parameter model trained for 5000 iterations. On a free Colab T4 that takes
    roughly 30-45 minutes; on a CPU (e.g. molab) it is much slower, so lower
    `max_iters`, `n_layer` and `n_embed` in the hyperparameters cell for quick runs.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Imports and hyperparameters
    """)


@app.cell
def _():
    import torch
    import torch.nn as nn
    from torch.nn import functional as F
    import numpy as np

    # hyperparams
    batch_size = 64
    block_size = 256
    max_iters = 5000
    learning_rate = 3e-4
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    eval_iters = 200
    eval_interval = 1000
    n_embed = 384
    n_head = 6
    n_layer = 6
    dropout = 0.2

    torch.manual_seed(1337)
    print("device:", device)
    return (
        F,
        batch_size,
        block_size,
        device,
        dropout,
        eval_interval,
        eval_iters,
        learning_rate,
        max_iters,
        n_embed,
        n_head,
        n_layer,
        nn,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data

    Downloads `input.txt` from GitHub if it is not already in the working directory,
    then builds a character-level tokenizer and a 90/10 train/validation split.
    """)


@app.cell
def _(torch):
    # Download Tiny Shakespeare from GitHub if it isn't already on disk
    import os
    import urllib.request

    DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

    if os.path.exists("input.txt"):
        with open("input.txt", "r", encoding="utf-8") as f:
            text = f.read()
    else:
        print("Downloading Tiny Shakespeare ...")
        with urllib.request.urlopen(DATA_URL) as resp:
            text = resp.read().decode("utf-8")
        # Cache it for later runs when the filesystem is writable
        try:
            with open("input.txt", "w", encoding="utf-8") as f:
                f.write(text)
        except OSError:
            pass

    characters = sorted(list(set(text)))
    vocab_size = len(characters)
    print(f"length of dataset in characters: {len(text):,}")
    print(f"vocab_size: {vocab_size}")

    string_to_int = {ch: i for i, ch in enumerate(characters)}
    int_to_string = {i: ch for i, ch in enumerate(characters)}
    def encode(s): return [string_to_int[c] for c in s]
    def decode(l): return "".join(int_to_string[i] for i in l)

    data_tokenised = torch.tensor(encode(text))
    n = int(0.9 * len(data_tokenised))
    train_data = data_tokenised[:n]
    val_data = data_tokenised[n:]
    print(data_tokenised.shape, data_tokenised.dtype)
    return decode, train_data, val_data, vocab_size


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Batching
    """)


@app.cell
def _(batch_size, block_size, device, torch, train_data, val_data):
    def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[i:i + block_size] for i in ix])
        y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y


    x_batch, y_batch = get_batch('train')
    print(x_batch.shape, y_batch.shape)
    return (get_batch,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model

    Token + position embeddings, then a stack of pre-norm blocks. Each block is
    multi-head causal self-attention followed by a feed-forward network, with
    residual connections around both.
    """)


@app.cell
def _(
    F,
    block_size,
    device,
    dropout,
    n_embed,
    n_head,
    n_layer,
    nn,
    torch,
    vocab_size,
):
    class Head(nn.Module):
        def __init__(self, head_size):
            super().__init__()
            self.key = nn.Linear(n_embed, head_size, bias=False)
            self.query = nn.Linear(n_embed, head_size, bias=False)
            self.value = nn.Linear(n_embed, head_size, bias=False)
            self.register_buffer('tril', torch.tril(
                torch.ones(block_size, block_size)))
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            B, T, C = x.shape
            k = self.key(x)
            q = self.query(x)
            weights = q @ k.transpose(-2, -1) * C ** -0.5
            weights = weights.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
            weights = F.softmax(weights, dim=-1)
            weights = self.dropout(weights)
            v = self.value(x)
            out = weights @ v
            return out


    class MultiHeadAttention(nn.Module):
        def __init__(self, num_heads, head_size):
            super().__init__()
            self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
            self.proj = nn.Linear(num_heads * head_size, n_embed)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            out = torch.cat([h(x) for h in self.heads], dim=-1)
            out = self.proj(out)
            return out


    class FeedForward(nn.Module):
        def __init__(self, n_embed):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_embed, 4 * n_embed),
                nn.ReLU(),
                nn.Linear(n_embed * 4, n_embed),
                nn.Dropout(dropout),
            )

        def forward(self, x):
            return self.net(x)


    class Block(nn.Module):
        def __init__(self, n_embed, num_heads):
            super().__init__()
            head_size = n_embed // num_heads
            self.sa = MultiHeadAttention(num_heads, head_size)
            self.ffwd = FeedForward(n_embed)
            self.ln1 = nn.LayerNorm(n_embed)
            self.ln2 = nn.LayerNorm(n_embed)

        def forward(self, x):
            x = x + self.sa(self.ln1(x))
            x = x + self.ffwd(self.ln2(x))
            return x


    class BigramLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
            self.position_embedding_table = nn.Embedding(block_size, n_embed)
            self.blocks = nn.Sequential(
                *[Block(n_embed, num_heads=n_head) for _ in range(n_layer)])
            self.lm_head = nn.Linear(n_embed, vocab_size)
            self.ln_f = nn.LayerNorm(n_embed)
            self.lm_head = nn.Linear(n_embed, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            token_embedding = self.token_embedding_table(idx)
            pos_embedding = self.position_embedding_table(
                torch.arange(T, device=device))
            x = token_embedding + pos_embedding
            x = self.blocks(x)
            x = self.ln_f(x)
            logits = self.lm_head(x)  # (B, T, vocab_size)
            if targets is None:
                loss = None
            else:
                B, T, C = logits.shape
                logits = logits.view(B * T, C)
                targets = targets.view(B * T)
                loss = F.cross_entropy(logits, targets)
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -block_size:]
                logits, loss = self(idx_cond)
                logits = logits[:, -1, :]
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
            return idx

    return (BigramLanguageModel,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training
    """)


@app.cell
def _(BigramLanguageModel, device, eval_iters, get_batch, torch):
    model = BigramLanguageModel()
    m = model.to(device)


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

    return estimate_loss, m


@app.cell
def _(
    decode,
    device,
    estimate_loss,
    eval_interval,
    get_batch,
    learning_rate,
    m,
    max_iters,
    torch,
):
    optimiser = torch.optim.AdamW(m.parameters(), lr=learning_rate)
    for step in range(max_iters):
        if step % eval_interval == 0:
            losses = estimate_loss()
            print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        xb, yb = get_batch('train')
        logits, loss = m(xb, yb)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scratch: the causal mask on a toy tensor
    """)


@app.cell
def _(F, nn, torch):
    # Scratch: the causal mask on a toy tensor
    B, T, C = 4, 8, 32
    x = torch.randn(B, T, C)

    head_size = 16
    key = nn.Linear(C, head_size, bias=False)
    query = nn.Linear(C, head_size, bias=False)
    value = nn.Linear(C, head_size, bias=False)

    k = key(x)
    q = query(x)

    weights = q @ k.transpose(-2, -1)

    tril = torch.tril(torch.ones(T, T))
    weights = weights.masked_fill(tril == 0, float('-inf'))
    weights = F.softmax(weights, dim=-1)

    v = value(x)
    out = weights @ v

    print("masked + softmaxed attention weights for batch item 0:")
    print(weights[0])
    print("output shape:", out.shape)


if __name__ == "__main__":
    app.run()
