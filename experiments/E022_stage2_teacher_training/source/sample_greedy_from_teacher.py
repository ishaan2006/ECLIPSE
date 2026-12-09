"""E022: five greedy continuations of 128 tokens from BOS for the trained teacher. Host only ([host-MPS] labels)."""

import sys
from pathlib import Path

import sentencepiece as spm
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "third_party/llama2.c"))
sys.path.insert(0, str(REPOSITORY_ROOT / "train"))
from model import ModelArgs, Transformer
from train_stage2_teacher import MODEL_ARGUMENTS

BEGINNING_OF_STORY_TOKEN_ID = 1
NUMBER_OF_SAMPLES = 5
NUMBER_OF_NEW_TOKENS = 128


def main() -> None:
    checkpoint = torch.load(REPOSITORY_ROOT / "build/P4-T05/run30k/teacher.pt", map_location="cpu")
    if checkpoint["model_arguments"] != MODEL_ARGUMENTS:
        raise ValueError("checkpoint architecture differs from MODEL_ARGUMENTS")
    model = Transformer(ModelArgs(**MODEL_ARGUMENTS))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    tokenizer = spm.SentencePieceProcessor(
        model_file=str(REPOSITORY_ROOT / "datasets/tinystories_vocab1024/tinystories_bpe1024.model"))
    header = (f"E022 greedy samples, teacher iteration {checkpoint['iteration']}, validation loss "
              f"{checkpoint['validation_loss']:.4f} nats [host-MPS, run on CPU for determinism]")
    output_lines = [header]
    for sample_index in range(NUMBER_OF_SAMPLES):
        tokens = torch.tensor([[BEGINNING_OF_STORY_TOKEN_ID]])
        with torch.no_grad():
            for _ in range(NUMBER_OF_NEW_TOKENS):
                next_token = model(tokens)[:, -1, :].argmax(dim=-1, keepdim=True)
                tokens = torch.cat([tokens, next_token], dim=1)
        output_lines.append(f"--- sample {sample_index} ---")
        output_lines.append(tokenizer.decode(tokens[0, 1:].tolist()))
    (Path(__file__).resolve().parent.parent / "samples.txt").write_text("\n".join(output_lines) + "\n")


if __name__ == "__main__":
    main()
