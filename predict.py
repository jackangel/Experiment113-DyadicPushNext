"""
predict.py - Interactive Text Generation for DyadicShelf LM (DyadicPush V2)
===========================================================================
Loads a trained DyadicShelf checkpoint and generates text autoregressively.
Supports:
- Command-line prompt generation: python predict.py --prompt "..."
- Interactive terminal chat mode (run without --prompt)
- Streaming token output with ByteLevel decoding
- Temperature, top-k, and nucleus (top-p) sampling
"""

import argparse
import os
import sys
from contextlib import nullcontext
import torch
from model import DyadicShelfConfig, DyadicShelfLM
from tokenizer import BPETokenizerWrapper, CharTokenizer
from external_shelf_store import ExternalShelfBank


def load_model_and_tokenizer(checkpoint_path: str, device: str):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint file '{checkpoint_path}' does not exist. "
            "Please train the model first with 'python train.py'."
        )

    print(f"[*] Loading checkpoint from '{checkpoint_path}'...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 1. Rebuild tokenizer
    tok_info = checkpoint.get("tokenizer", {})
    tok_type = tok_info.get("type", "unknown")

    if tok_type == "bpe":
        tokenizer = BPETokenizerWrapper.from_json_str(tok_info["data"])
    elif tok_type == "char":
        tokenizer = CharTokenizer.from_dict(tok_info)
    else:
        tok_json_path = os.path.join(os.path.dirname(checkpoint_path), "tokenizer.json")
        if os.path.exists(tok_json_path):
            tokenizer = BPETokenizerWrapper.from_file(tok_json_path)
        else:
            raise RuntimeError("Could not reconstruct tokenizer from checkpoint.")

    # 2. Rebuild model
    config_dict = checkpoint["config"]
    config = DyadicShelfConfig(**config_dict)
    model = DyadicShelfLM(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    num_params = model.get_num_params()
    val_loss = checkpoint.get("val_loss", None)
    step = checkpoint.get("step", None)
    print(f"[*] Model loaded: {num_params:,} parameters (~{num_params / 1e6:.2f}M)")
    if step is not None:
        print(f"[*] Trained for {step} steps" + (f" (best val loss: {val_loss:.4f})" if val_loss else ""))

    return model, tokenizer, config


def generate_streaming(
    model: DyadicShelfLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    device: str = "cpu",
    repetition_penalty: float = 1.0,
    shelf_bank: ExternalShelfBank = None,
):
    encoded = tokenizer.encode(prompt)
    if not encoded:
        encoded = [0]
    idx = torch.tensor([encoded], dtype=torch.long, device=device)

    print("-" * 60)
    print(prompt, end="", flush=True)

    generated_indices = list(encoded)
    max_len = model.config.max_seq_len
    spilled_until = 0
    chunk_sz = shelf_bank.chunk_size if shelf_bank is not None else model.config.chunk_size
    ctx_mgr = shelf_bank.temporary_shelves() if shelf_bank is not None else nullcontext()

    with ctx_mgr:
        for _ in range(max_new_tokens):
            if idx.size(1) > max_len:
                overflow = idx.size(1) - max_len
                if shelf_bank is not None:
                    if spilled_until == 0:
                        shelf_bank.ingest_tokens(idx[0, :overflow])
                        spilled_until = overflow
                    elif overflow - spilled_until >= chunk_sz:
                        n_full = ((overflow - spilled_until) // chunk_sz) * chunk_sz
                        end_sp = spilled_until + n_full
                        shelf_bank.ingest_tokens(idx[0, spilled_until:end_sp])
                        spilled_until = end_sp
                idx_cond = idx[:, -max_len:]
            else:
                idx_cond = idx

            with torch.no_grad():
                logits, _ = model(idx_cond, shelf_bank=shelf_bank)

            next_logits = logits[:, -1, :] / max(temperature, 1e-5)

            if repetition_penalty and repetition_penalty != 1.0:
                token_ids = torch.unique(idx_cond)
                pen = torch.ones_like(next_logits)
                pen[:, token_ids] = repetition_penalty
                next_logits = torch.where(next_logits < 0, next_logits * pen, next_logits / pen)

            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("Inf")

            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                next_logits[:, indices_to_remove] = -float("Inf")

            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            next_id = next_token.item()

            # Decode token and stream to stdout
            token_str = tokenizer.decode([next_id])
            print(token_str, end="", flush=True)

            idx = torch.cat((idx, next_token), dim=1)
            generated_indices.append(next_id)

    print("\n" + "-" * 60)
    return tokenizer.decode(generated_indices)


def main():
    parser = argparse.ArgumentParser(description="Predict / Generate text using DyadicShelf LM (DyadicPush V2)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt", help="Path to checkpoint")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt text for generation")
    parser.add_argument("--max_tokens", type=int, default=128, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k threshold")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p cumulative probability threshold")
    parser.add_argument("--repetition_penalty", type=float, default=1.0, help="Penalty on tokens already in context (>1 discourages repetition; 1 disables)")
    parser.add_argument("--shelf_bank", type=str, default=None, help="Optional path to ExternalShelfBank checkpoint (.pt)")
    parser.add_argument("--context_file", type=str, default=None, help="Optional long text file to temporarily ingest into ExternalShelfBank for this session")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    args = parser.parse_args()

    model, tokenizer, config = load_model_and_tokenizer(args.checkpoint, args.device)

    shelf_bank = None
    if getattr(config, "use_external_shelf_bank", False):
        bank_path = args.shelf_bank
        if bank_path is None:
            cand = os.path.join(os.path.dirname(args.checkpoint), "shelf_bank_checkpoint.pt")
            if os.path.exists(cand):
                bank_path = cand
        if bank_path is not None or args.context_file is not None:
            shelf_bank = ExternalShelfBank(
                d_key=config.external_bank_key_dim,
                chunk_size=config.external_bank_chunk_size,
                max_shelves=1_000_000,
                device="cpu",
                pin_memory=str(args.device).startswith("cuda"),
                vocab_size=config.vocab_size,
            )
            if bank_path is not None and os.path.exists(bank_path):
                shelf_bank.load(bank_path)

    ctx_tokens = None
    if args.context_file is not None:
        with open(args.context_file, "r", encoding="utf-8") as f:
            ctx_tokens = tokenizer.encode(f.read())
        print(f"[*] Temporarily ingesting {len(ctx_tokens):,} context tokens from '{args.context_file}' (ephemeral, not saved)...")

    def _run():
        if args.prompt is not None:
            generate_streaming(
                model,
                tokenizer,
                prompt=args.prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                device=args.device,
                repetition_penalty=args.repetition_penalty,
                shelf_bank=shelf_bank,
            )
        else:
            print("\n" + "=" * 60)
            print("DyadicShelf LM (DyadicPush V2): Interactive Prediction Mode")
            print("Enter a prompt and press Enter to generate text.")
            print("Type 'exit' or press Ctrl+C to terminate.")
            print("=" * 60)

            while True:
                try:
                    user_prompt = input("\nPrompt > ").strip()
                    if not user_prompt:
                        continue
                    if user_prompt.lower() in ("exit", "quit", "q"):
                        print("Exiting.")
                        break
                    generate_streaming(
                        model,
                        tokenizer,
                        prompt=user_prompt,
                        max_new_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        device=args.device,
                        repetition_penalty=args.repetition_penalty,
                        shelf_bank=shelf_bank,
                    )
                except (KeyboardInterrupt, EOFError):
                    print("\nExiting.")
                    break

    if shelf_bank is not None and ctx_tokens is not None:
        with shelf_bank.temporary_shelves(ctx_tokens):
            print(f"[*] Temporary context active: {shelf_bank.num_shelves:,} total shelves during session.")
            _run()
        print(f"[*] Temporary context cleared: {shelf_bank.num_shelves:,} persistent shelves retained.")
    else:
        _run()


if __name__ == "__main__":
    main()
