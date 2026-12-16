import torch, torch.nn as nn

vocab, embedding_dim, block_size = 10, 3, 5

# ------ part 1 embedding
emb = nn.Embedding(vocab, embedding_dim)

tokens = torch.tensor([2, 9, 8])

embedding = emb(tokens)
print(embedding)

# ------ part 2 positional embedding
position_embedding = nn.Embedding(
    block_size,
    embedding_dim
)

positions = torch.arange(3)
print(positions)
pos_emb = position_embedding(positions)
print(pos_emb)

# ------ part 3 profit!
x = embedding + pos_emb
print(x)
print(x.shape)