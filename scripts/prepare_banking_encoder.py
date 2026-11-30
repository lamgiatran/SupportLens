"""Download the artifact-pinned encoder before starting the offline API."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    config = json.loads(Path("artifacts/handoff50/h1/encoder_config.json").read_text(encoding="utf-8"))
    path = snapshot_download(
        repo_id=config["model_id"], revision=config["revision"],
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
    )
    print(json.dumps({"model_id": config["model_id"], "revision": config["revision"],
                      "snapshot": path}))


if __name__ == "__main__":
    main()
