import marimo

__generated_with = "0.24.2"
app = marimo.App()


@app.cell
def imports():
    import torch
    import torch.nn as nn
    from torch.nn import functional as F
    import numpy as np

    return F, nn, torch


@app.cell
def input_text():
    with open('input.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    # print(len(text))
    characters = sorted(list(set(text)))
    vocab_size = len(characters)
    # print(''.join(characters))
    # print(vocab_size)
    return characters, text, vocab_size


@app.cell
def tokenising(characters, text, torch):
    string_to_int = {ch: i for i, ch in enumerate(characters)}
    int_to_string = {i: ch for i, ch in enumerate(characters)}
    def encode(s): return [string_to_int[c] for c in s]
    def decode(l): return "".join(int_to_string[i] for i in l)
    data_tokenised = torch.tensor(encode(text))
    # print(data_tokenised.shape, data.dtype)
    # print(encode("Hello my name is Charles"))
    # print(decode(encode("Hello my name is Charles")))
    return data_tokenised, decode


@app.cell
def data_split(data_tokenised):
    n = int(0.9 * len(data_tokenised))
    train_data = data_tokenised[:n]
    val_data = data_tokenised[n:]
    return train_data, val_data


@app.cell
def transformer_input(torch, train_data, val_data):
    torch.manual_seed(1337)
    batch_size = 4  # how many independent sequuences being processed in parallel
    context_length = 8  # also called block size

    # print(train_data[:context_length + 1])

    def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - context_length, (batch_size,))
        x = torch.stack([data[i:i + context_length] for i in ix])
        y = torch.stack([data[i + 1:i + context_length + 1] for i in ix])
        return x, y

    x_batch, y_batch = get_batch('train')
    # print('inputs:')
    # print(x_batch.shape)
    # print(x_batch)
    # print('targets:')
    # print(y_batch.shape)
    # print(y_batch)
    return x_batch, y_batch, get_batch


@app.cell
def model(F, decode, nn, torch, vocab_size, x_batch, y_batch):
    torch.manual_seed(1337)

    class BigramLanguageModel(nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        def forward(self, idx, targets=None):
            logits = self.token_embedding_table(idx)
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
                logits, loss = self(idx)
                logits = logits[:, -1, :]
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
            return idx

    m = BigramLanguageModel(vocab_size)
    # logits, loss = m(x_batch, y_batch)
    # print(logits.shape)
    # print(loss)
    # print(decode(m.generate(idx=torch.zeros(
    #     (1, 1), dtype=torch.long), max_new_tokens=100)[0].tolist()))
    return m


@app.cell
def optimiser(get_batch, m):
    optimiser = torch.optim.AdamW(m.parameters(), lr=1e-3)
    b_size = 32
    for steps in range(10000):
        xb, yb = get_batch('train')
        logits, loss = m(xb, yb)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    # print(loss.item())
    print(decode(m.generate(idx=torch.zeros(
        (1, 1), dtype=torch.long), max_new_tokens=500)[0].tolist()))

    return


if __name__ == "__main__":
    app.run()
