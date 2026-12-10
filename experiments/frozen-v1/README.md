# Original research pipeline

This directory preserves the exact Python files, schemas, and requirements used
for both original article runs. SHA256 checksums are in `manifest.json` and the
original `data/robustness/protocol.json`. These historical source files are
excluded from automatic formatting to preserve their hashes.

The maintained implementation at the repository root includes style fixes and
more defensive handling of malformed model evidence. It is a later code version;
the existing scientific results are not relabelled as outputs of that version.

`scripts/robustness.py run` copies this original runtime and the variant inputs
into a temporary project directory, executes it, and retains its logs. This keeps
the original and perturbed examples on the same pipeline. Human annotations are
not copied into the model's working directory. The original OpenRouter settings
and external key file are used after the normal review/gold checks.

Portable original run metadata is in `data/experiments/provenance/`. The raw
outputs it references are retained in `outputs/p25_deepseek_*_run01.jsonl` and
`outputs/p50_deepseek_*_run01.jsonl`. Historical log paths remain unchanged;
the index maps their immutable content to paths relative to this checkout.
