import torch
import torch.nn as nn
import torch.functional as F
from torch import Tensor

class AmableCustomCausalSelfAttention(nn.Module):
    def __init__(self, input_size, dimensions_attention_layers):
        super().__init__()

        self.dimensions_attention_layers = dimensions_attention_layers

        self.layer_query = nn.Linear(input_size, dimensions_attention_layers, bias=False)
        self.layer_key = nn.Linear(input_size, dimensions_attention_layers, bias=False)
        self.layer_value = nn.Linear(input_size, dimensions_attention_layers, bias=False)

        # Causal Masking
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(dimensions_attention_layers, dimensions_attention_layers))
        )

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        _, number_tokens, _ = idx.shape

        matrix_result_Q = self.layer_query(idx)
        matrix_result_K = self.layer_key(idx)
        matrix_result_V = self.layer_value(idx)

        # Attention = V * Softmax of( (Q * Transpose_K) / square root of(transformer dimension) )
        scores = matrix_result_Q @ matrix_result_K.transpose(-2, -1) # @ is matrix multiplication, like * but with matrices
        scores = scores / (self.dimensions_attention_layers ** 0.5)

        # We add Causal Masking BEFORE we do the softmax. This way the next tokens ins the sequence knowlodge is erased and the network doesn t cheat ;)
        scores = scores.masked_fill(
            self.tril[:number_tokens, :number_tokens] == 0,
            float("-inf")
        )
        """
        Causal Masking example:
        1 0 0 0
        1 1 0 0
        1 1 1 0
        1 1 1 1
        That way token nº2 doesn t know tokens nº3 and nº4, and then it doesn t cheat on training ;)
        """

        # We continue with the attention calculations
        matrix_result_A = F.softmax(scores, dim=-1)

        attention = matrix_result_A @ matrix_result_V

        return attention


# TODO Multihead todo next
class AmableCustomMultiheadAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return "TODO"
