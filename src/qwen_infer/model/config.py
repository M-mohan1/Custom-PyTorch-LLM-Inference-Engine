from dataclasses import dataclass
import json
from pathlib import Path
from huggingface_hub import hf_hub_download


@dataclass
class ModelConfig:
    vocab_size: int = 151936
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    attention_qkv_bias: bool = True

    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_attention_heads == 0
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        assert self.num_attention_heads % self.num_key_value_heads == 0
        return self.num_attention_heads // self.num_key_value_heads

    def kv_cache_bytes(self, batch_size: int, max_seq_len: int, dtype_bytes: int = 2) -> int:
        """Total bytes for static K + V cache across all layers."""
        elements_per_layer = 2 * batch_size * self.num_key_value_heads * max_seq_len * self.head_dim
        return self.num_hidden_layers * elements_per_layer * dtype_bytes

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            max_position_embeddings=raw["max_position_embeddings"],
            rms_norm_eps=raw["rms_norm_eps"],
            rope_theta=raw.get("rope_theta", 1_000_000.0),
            tie_word_embeddings=raw.get("tie_word_embeddings", True),
            attention_qkv_bias=True,  # Qwen2 / Qwen2.5 architectural spec
        )

    @classmethod
    def from_hf(cls, repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> "ModelConfig":
        config_path = hf_hub_download(repo_id=repo_id, filename="config.json")
        return cls.from_json(config_path)
