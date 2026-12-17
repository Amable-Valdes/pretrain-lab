from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class GPTConfig:
    tokenizer_vocab_size: int = 50257
    vocabulary_size: int = 50304  # GPT-2 vocab padded to a multiple of 64
    context_length: int = 512  # Max context length. It is called too "Block size" because we use a "block" of tokens from the original text (not all the text, a block)
    dimension_model: int = 384
    n_layer: int = 6
    n_head: int = 6
    dropout: float = 0.0


class CustomGPT(nn.Module):
    def __init__(self, config: GPTConfig | None = None):
        super().__init__()

        # config
        if config is None:
            self.config = GPTConfig()
        else:
            self.config = config

        self.layer_semantic_meaning_embedding = nn.Embedding(
            self.config.vocabulary_size, self.config.dimension_model
        )

        self.layer_positional_embedding = nn.Embedding(
            self.config.context_length, self.config.dimension_model
        )

        # TODO I will continue writing all the layers and the attention

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        input_tokens = idx  # Because i hate acronyms!!! like 'd', 'p', 'idx'. Is it so hard for mathematicians to write 'dimensions', 'probability', 'index'???

        self.input_asserts(
            input_tokens
        )  # we check we have a Batch B, tokens T and valid context less than self.context_length

        # input_tokens = (batch, number_tokens)

        embedding_semantic_meaning = self.layer_semantic_meaning_embedding(input_tokens)
        # embedding_semantic_meaning = (batch, number_tokens, dimension_model)

        _, number_tokens = input_tokens.shape
        positions = torch.arange(number_tokens, device=input_tokens.device)
        embedding_positional = self.layer_positional_embedding(positions)
        # embedding_positional = (number_tokens, dimension_model)

        final_embedding = embedding_semantic_meaning + embedding_positional
        # final_embedding = (batch, number_tokens, dimension_model). This sum works by pytorch broadcasting in different dimmensions ([batch, number_tokens, dimension_model] + [number_tokens, dimension_model], broadcasting copy dimensions to sum it to the other dimension)

        # TODO I will continue writing all the layers and the attention

        logits = None
        loss = None
        return logits, loss

    def input_asserts(self, input_tokens: Tensor):
        if input_tokens.ndim != 2:
            raise ValueError(f"Expected (batch, tokens), got shape {tuple(input_tokens.shape)}")
        batch_size, num_tokens = input_tokens.shape
        if num_tokens > self.config.context_length:
            raise ValueError(
                f"Sequence length {num_tokens} exceeds context_length {self.config.context_length}"
            )


if __name__ == "__main__":
    my_gpt = CustomGPT()
    my_gpt(
        torch.tensor([
            [1, 9, 5],
            [7, 2, 5]
        ])
    )
