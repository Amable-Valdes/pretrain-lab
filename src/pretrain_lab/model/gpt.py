import torch
import torch.nn as nn
from torch import Tensor

import tiktoken

import string

#@dataclass
class GPTConfig:
    vocabulary_size: int = 50304   # GPT-2 vocab padded to a multiple of 64
    block_size: int = 512     # Max context length
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 384
    dropout: float = 0.0

class CustomGPT(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.config = config
        
        # TODO I will continue writing all the layers and the attention
        
    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        # TODO
        logics = None
        return logics

class TextGenerator():
    def __init__(self):
        # Encoder init
        self.text_encoder_decoder = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.text_encoder_decoder.n_vocab # gpt2 tiktoken encoder has a vocabulary size of 50257
        print(f"vocab size: {self.vocab_size}")
        self.special_token_end_of_text = self.text_encoder_decoder.eot_token # token 50256, <|endoftext|>, used to indicate end of documents

        # Model
        self.gpt = CustomGPT(GPTConfig)

        # Others
        self.max_size_output = 10000

    def generate_text(self, input_text: string) -> string:
        print(f"text input: {input_text}")
            
        tokens = self.text_encoder_decoder.encode_ordinary(input_text)
        print(f"text input encoded as tokens: {tokens}")
            
        for iteration in range(self.max_size_output):
            logits = self.gpt(tokens)
            new_token = self.special_token_end_of_text #TODO decode logits, add token and repeat. Forn now i finish it like this, implement later
            if new_token == self.special_token_end_of_text:
                break
            
        output_text = self.text_encoder_decoder.decode(tokens) # TODO Concatenate the model next token prediction with the input. For now i left this placeholder
        print(f"text output after model prediction of next token: {tokens}")
        return output_text

if __name__ == "__main__":
    my_gpt = TextGenerator()
    my_gpt.generate_text("this text is")