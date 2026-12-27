"""Materialize the pinned snapshot without starting a server."""

from huggingface_hub import snapshot_download

from playground.settings import FILES, MODEL, REVISION

if __name__ == "__main__":
    print(snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, max_workers=3))
