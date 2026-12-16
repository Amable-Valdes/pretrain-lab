import torch
import torch.nn as nn

torch.manual_seed(0)

vocab, embedding_dim, block_size = 10, 4, 5  # RoPE needs an even dimension (it rotates pairs)

# ------ part 1 embedding (same as before, but NO positional embedding is added)
emb = nn.Embedding(vocab, embedding_dim)

tokens = torch.tensor([2, 9, 8])
x = emb(tokens)  # (T, d)
print("token embeddings:\n", x)

# RoPE is not applied to x. It is applied inside attention, to the queries and keys.
W_q = nn.Linear(embedding_dim, embedding_dim, bias=False)
W_k = nn.Linear(embedding_dim, embedding_dim, bias=False)
q = W_q(x)  # (T, d)
k = W_k(x)  # (T, d)


# ------ part 2 precompute the rotation angles
# The d dimensions are grouped into d/2 pairs: (0,1), (2,3), ...
# Pair i rotates at its own frequency: theta_i = base^(-2i/d).
# The first pairs spin fast (fine, local position), the last ones slowly (coarse, long range).
def rope_angles(block_size, dim, base=10000.0):
    i = torch.arange(dim // 2)
    theta = base ** (-2 * i / dim)  # (d/2,)
    positions = torch.arange(block_size)  # (block_size,)
    angles = torch.outer(positions, theta)  # (block_size, d/2): angle = position * theta_i
    return torch.cos(angles), torch.sin(angles)


cos, sin = rope_angles(block_size, embedding_dim)
print("\nangles (cos) per position and pair:\n", cos)


# ------ part 3 apply the rotation
# Each 2D pair (a, b) is rotated by its angle:
#   a' = a*cos - b*sin
#   b' = a*sin + b*cos
def apply_rope(v, cos, sin):
    T = v.shape[-2]
    cos, sin = cos[:T], sin[:T]  # only the positions that are actually used
    a = v[..., 0::2]  # first element of each pair
    b = v[..., 1::2]  # second element of each pair
    a_rot = a * cos - b * sin
    b_rot = a * sin + b * cos
    out = torch.stack([a_rot, b_rot], dim=-1)  # (..., T, d/2, 2)
    return out.flatten(-2)  # interleave back: (..., T, d)


q_rot = apply_rope(q, cos, sin)
k_rot = apply_rope(k, cos, sin)
print("\nq before RoPE:\n", q)
print("q after RoPE:\n", q_rot)

# Position 0 has angle 0, so its vector does not change
print("\nposition 0 unchanged:", torch.allclose(q[0], q_rot[0]))

# A rotation does not change a vector's length: no information is lost
print("norms preserved:     ", torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1)))

# ------ part 4 attention scores depend only on RELATIVE distance
scores = q_rot @ k_rot.T  # (T, T), what attention uses
print("\nattention scores:\n", scores)

# Proof: put the SAME query/key pair at different absolute positions with the same gap.
# The score only depends on (m - n), not on m and n separately.
q_vec, k_vec = q[0], k[1]


def score_at(m, n):
    qm = apply_rope(q_vec.expand(block_size, -1), cos, sin)[m]
    kn = apply_rope(k_vec.expand(block_size, -1), cos, sin)[n]
    return (qm @ kn).item()


print("\nsame q and k, gap of 1 position:")
for m, n in [(1, 0), (2, 1), (4, 3)]:
    print(f"  q at {m}, k at {n} -> score {score_at(m, n):.5f}")

print("same q and k, gap of 3 positions:")
for m, n in [(3, 0), (4, 1)]:
    print(f"  q at {m}, k at {n} -> score {score_at(m, n):.5f}")
