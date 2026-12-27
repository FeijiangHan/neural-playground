import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
FILES = ["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"]
PINNED_FILES = {
    "config.json": "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "model.safetensors-00001-of-00001.safetensors": "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1",
}
SNAPSHOT_FILES = {
    **PINNED_FILES,
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "model.safetensors.index.json": "aca8afed9da75b0f050b408d270766fd77627f1af401e240f61c3b47d0db02f9",
}


def verified_local(root: Path):
    """A renamed local folder is not evidence of correspondence to the signed labels."""
    if {p.name for p in root.glob("*.safetensors")} != {
        n for n in SNAPSHOT_FILES if n.endswith(".safetensors")
    }:
        return False
    for name, sha in SNAPSHOT_FILES.items():
        path = root / name
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                return False
    return True


@dataclass(frozen=True)
class Settings:
    model_dir: str = ""
    device: str = "auto"
    dtype: str = "float32"
    location: str = "local"
    offline: bool = False

    @classmethod
    def env(cls):
        return cls(
            model_dir=os.getenv("NP_MODEL_DIR", ""),
            device=os.getenv("NP_DEVICE", "auto"),
            dtype=os.getenv("NP_DTYPE", "float32"),
            location=os.getenv("NP_LOCATION", "local"),
            offline=os.getenv("NP_OFFLINE", "0") == "1" or os.getenv("HF_HUB_OFFLINE", "0") == "1",
        )

    def resolve(self) -> tuple[str, str]:
        if self.location not in {"local", "remote"}:
            raise ValueError("NP_LOCATION must be local or remote.")
        if self.model_dir:
            root = Path(self.model_dir).expanduser().resolve()
            if not (root / "config.json").is_file() or not list(root.glob("*.safetensors")):
                raise ValueError(
                    "NP_MODEL_DIR needs config.json, tokenizer files and safetensors. Check the folder."
                )
            return str(root), REVISION if verified_local(root) else "local-unverified"
        from huggingface_hub import snapshot_download

        try:
            # Cached snapshots need no network, even when the online fallback is enabled.
            root = snapshot_download(
                MODEL, revision=REVISION, allow_patterns=FILES, local_files_only=True
            )
            if any(not (Path(root) / name).is_file() for name in SNAPSHOT_FILES):
                raise FileNotFoundError("Incomplete snapshot")
        except (OSError, ValueError) as exc:
            if self.offline:
                raise RuntimeError(
                    "Weights are missing. Run python -m tools.download online or set NP_MODEL_DIR."
                ) from exc
            root = snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, max_workers=3)
        return root, REVISION
