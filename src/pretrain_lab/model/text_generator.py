import tiktoken
import torch
from tiktoken import Encoding

from pretrain_lab.model.gpt import CustomGPT


class TextGenerator:
    def __init__(self, model: CustomGPT = None, tokenizer: Encoding = None):
        # Encoder init
        if tokenizer is None:
            self.tokenizer = tiktoken.get_encoding("gpt2")
        else:
            self.tokenizer = tokenizer
        self.vocab_size = (
            self.tokenizer.n_vocab
        )  # gpt2 tiktoken encoder has a vocabulary size of 50257
        print(f"vocab size: {self.vocab_size}")
        self.special_token_end_of_text = (
            self.tokenizer.eot_token
        )  # token 50256, <|endoftext|>, used to indicate end of documents

        # Model
        if model is None:
            self.gpt = CustomGPT()
        else:
            self.gpt = model

        self.gpt.eval()

    @torch.no_grad()
    def generate_text(self, input_text: str, max_new_tokens_generated: int = 200) -> str:
        print(f"text input: {input_text}")

        tokens = self.tokenizer.encode_ordinary(input_text)
        print(f"text input encoded as tokens: {tokens}")

        for iteration in range(max_new_tokens_generated):
            logits = self.gpt(tokens)
            new_token = self.special_token_end_of_text  # TODO decode logits, add token and repeat. Forn now i finish it like this, implement later
            if new_token == self.special_token_end_of_text:
                break

        output_text = self.tokenizer.decode(
            tokens
        )  # TODO Concatenate the model next token prediction with the input. For now i left this placeholder
        print(f"text output after model prediction of next token: {tokens}")
        return output_text


if __name__ == "__main__":
    my_gpt = TextGenerator()
    my_gpt.generate_text("this text is")
