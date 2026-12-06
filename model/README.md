# Artifact layout

Place the selected checkpoint and the pinned config/tokenizer files under the same local directory, using the layout below. The Python package contains the authoritative [SHA-256 manifest](../src/crisisalign/manifest.json).

```text
model/local/
  crisisalign-v5-seed43.pt
  text/
    config.json
    bpe.codes
    tokenizer.json
    vocab.txt
  image/
    config.json
```

Use `python -m crisisalign.fetch_assets model/local` once with network access, or place the byte-identical files there directly. The original checkpoint contains both encoder weights, so the pinned model weights and CLIP tokenizer are unnecessary. Keep this directory and the raw dataset outside ordinary Git history.
