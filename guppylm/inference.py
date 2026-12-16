"""GuppyLM inference — simple chat."""

import json
import os
import time
import uuid

import torch
from tokenizers import Tokenizer

from .config import GuppyConfig, QatConfig
from .model import GuppyLM


class GuppyInference:
    def __init__(self, checkpoint_path, tokenizer_path=None, device="cpu", verbose=True):
        self.device = torch.device(device)
        self.verbose = verbose

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        # Load config.json from same directory as the model file
        config_dir = os.path.dirname(os.path.abspath(checkpoint_path))
        config_path = os.path.join(config_dir, "config.json")

        # Extract state_dict — handle both legacy and standard formats
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt

        # Load config — try config.json first, fall back to embedded config
        raw_cfg = None
        if os.path.exists(config_path):
            with open(config_path) as f:
                raw_cfg = json.load(f)
            cfg = raw_cfg.get("model", raw_cfg)
            # Support both HF standard keys and our own keys
            self.config = GuppyConfig(
                vocab_size=cfg.get("vocab_size", 4096),
                max_seq_len=cfg.get(
                    "max_position_embeddings", cfg.get("max_seq_len", 128)
                ),
                d_model=cfg.get("hidden_size", cfg.get("d_model", 384)),
                n_layers=cfg.get("num_hidden_layers", cfg.get("n_layers", 6)),
                n_heads=cfg.get("num_attention_heads", cfg.get("n_heads", 6)),
                ffn_hidden=cfg.get("intermediate_size", cfg.get("ffn_hidden", 768)),
                dropout=cfg.get("hidden_dropout_prob", cfg.get("dropout", 0.1)),
                pad_id=cfg.get("pad_token_id", cfg.get("pad_id", 0)),
                bos_id=cfg.get("bos_token_id", cfg.get("bos_id", 1)),
                eos_id=cfg.get("eos_token_id", cfg.get("eos_id", 2)),
            )
        elif isinstance(ckpt, dict) and "config" in ckpt:
            valid_fields = {f.name for f in GuppyConfig.__dataclass_fields__.values()}
            self.config = GuppyConfig(
                **{k: v for k, v in ckpt["config"].items() if k in valid_fields}
            )
        else:
            print("Warning: No config found, using defaults")
            self.config = GuppyConfig()

        # Resolve tokenizer from the training data_dir.
        if tokenizer_path is None:
            data_dir = (raw_cfg or {}).get("train", {}).get("data_dir", "data")
            tokenizer_path = os.path.join(data_dir, "tokenizer.json")
            if not os.path.exists(tokenizer_path):
                raise FileNotFoundError(
                    f"Tokenizer not found at {tokenizer_path}; pass --tokenizer explicitly."
                )
        self.tokenizer_path = tokenizer_path
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        if self.verbose:
            print(f"Tokenizer loaded: {tokenizer_path}")

        qat_cfg = (raw_cfg or {}).get("qat") or (ckpt.get("qat") if isinstance(ckpt, dict) else None)
        self.qat = None
        if qat_cfg:
            fields = QatConfig.__dataclass_fields__
            self.qat = QatConfig(**{k: v for k, v in qat_cfg.items() if k in fields})

        self.model = GuppyLM(self.config).to(self.device)
        if self.qat is not None:
            from .qat import convert_qat, describe_qat, prepare_qat

            self.model = prepare_qat(self.model, self.qat, self.device)
            if self.verbose:
                print(describe_qat(self.model, self.qat))
        filtered = {k: v for k, v in state_dict.items() if k in self.model.state_dict()}
        self.model.load_state_dict(filtered)
        if self.qat is not None and self.qat.mode == "graph":
            self.model = self._convert_or_keep_fake_quantized(verbose=self.verbose)
        self.model.eval()

        total, _ = self.model.param_count()
        if self.verbose:
            print(f"GuppyLM loaded: {total/1e6:.1f}M params")

    def _convert_or_keep_fake_quantized(self, verbose=True):
        """Turn a graph mode QAT model into a quantized graph, or keep fake quantization if that cannot run."""
        from .qat import convert_qat, prepare_qat

        probe = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        try:
            fresh = prepare_qat(GuppyLM(self.config).to(self.device), self.qat, self.device)
            fresh.load_state_dict(self.model.state_dict())
            converted = convert_qat(fresh)
            with torch.no_grad():
                converted(probe)
        except (RuntimeError, TypeError, NotImplementedError) as e:
            if verbose:
                print(f"Quantized graph cannot run on {self.device.type} ({e}); keeping the fake-quantized graph")
            return self.model
        if verbose:
            print("Converted the QAT graph to a quantized model")
        return converted

    def chat_completion(
        self, messages, temperature=0.7, max_tokens=64, top_k=50, **kwargs
    ):
        """Chat completion — takes messages, returns response."""
        prompt = self.format_prompt(messages)
        input_ids = self.tokenizer.encode(prompt).ids
        prompt_tokens = len(input_ids)
        input_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        output_t, _ = self.model.generate(input_t, max_tokens, temperature, top_k)
        output_text = self.tokenizer.decode(output_t[0].tolist()[prompt_tokens:])
        # Truncate at first <|im_end|> — don't let the model leak into the next turn
        if "<|im_end|>" in output_text:
            output_text = output_text.split("<|im_end|>")[0]
        # Also strip any <|im_start|> fragments
        if "<|im_start|>" in output_text:
            output_text = output_text.split("<|im_start|>")[0]
        resp_text = output_text.strip()

        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": resp_text},
                }
            ],
        }

    def format_prompt(self, messages):
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content") or ""
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)


def main():
    import argparse

    p = argparse.ArgumentParser(description="Chat with Guppy")
    p.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    p.add_argument("--tokenizer", default=None,
                   help="默认根据 checkpoint 目录的 config.json 自动选择")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--prompt", "-p", help="Single prompt mode: ask one question and exit"
    )
    args = p.parse_args()

    engine = GuppyInference(args.checkpoint, args.tokenizer, args.device)

    if args.prompt:
        result = engine.chat_completion([{"role": "user", "content": args.prompt}])
        print(result["choices"][0]["message"]["content"])
        return

    print("\nGuppy Chat (type 'quit' to exit)")
    while True:
        inp = input("\nYou> ").strip()
        if inp.lower() in ("quit", "exit", "q"):
            break
        result = engine.chat_completion([{"role": "user", "content": inp}])
        msg = result["choices"][0]["message"]
        if msg.get("content"):
            print(f"Guppy> {msg['content']}")


if __name__ == "__main__":
    main()
