import torch, torch.nn as nn

vocab, d = 10, 3
emb = nn.Embedding(vocab, d)

tokens = torch.tensor([2, 9, 8])

print(emb(tokens))
