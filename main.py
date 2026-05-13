import argparse

import torch

from config import BASE_CONFIG, MODEL_CONFIGS
from generate import generate, get_tokenizer, text_to_token_ids, token_ids_to_text
from load_weights import download_and_load_gpt2, load_weights_into_gpt
from model import GPTModel


def build_config(model_size):
    config = BASE_CONFIG.copy()
    config.update(MODEL_CONFIGS[model_size])
    return config


def main():
    parser = argparse.ArgumentParser(description="GPT-2 text generation from scratch")
    parser.add_argument("--model_size", type=str, default="124M", choices=MODEL_CONFIGS.keys())
    parser.add_argument("--prompt", type=str, default="The future of artificial intelligence")
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--models_dir", type=str, default="GPT-2")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--verify_ssl", action="store_true")
    parser.add_argument("--verbose_download", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = build_config(args.model_size)
    tokenizer = get_tokenizer()

    print(f"Using device: {device}")
    print(f"Loading GPT-2 {args.model_size}...")

    _, params = download_and_load_gpt2(
        model_size=args.model_size,
        models_dir=args.models_dir,
        verify_ssl=args.verify_ssl,
        verbose=args.verbose_download,
    )

    gpt = GPTModel(config)
    load_weights_into_gpt(gpt, params)
    gpt.to(device)
    gpt.eval()

    torch.manual_seed(args.seed)

    input_ids = text_to_token_ids(args.prompt, tokenizer).to(device)

    output_ids = generate(
        model=gpt,
        idx=input_ids,
        max_new_tokens=args.max_new_tokens,
        context_size=config["context_length"],
        top_k=args.top_k,
        temperature=args.temperature,
    )

    output_text = token_ids_to_text(output_ids, tokenizer)
    print("\nOutput text:\n")
    print(output_text)


if __name__ == "__main__":
    main()