# HED2ML

**A semantic event-to-tensor compiler and cross-dataset task harmonizer for BIDS/NWB + HED to PyTorch.**

## Why HED2ML?

The INCF ecosystem already standardizes event semantics (HED 8.x and HED-SCORE 2.0.0+) and provides PyTorch-native electrophysiology loaders (EEGDash/Braindecode). Cross-dataset ML pipelines still hand-code fragile dataset-specific integer mappings such as `S 11 -> 0` or `stim_left -> 1`.

**HED2ML** fills that missing bridge without inventing a new storage format or duplicating waveform I/O:

1. **Ontology-aligned multi-label targets:** Resolve BIDS `events.tsv` and `events.json` sidecars into deterministic hierarchical PyTorch target tensors.
2. **Artifact and clinical quality masks:** Detect standardized HED artifact tags and emit sample-level boolean masks.
3. **Leakage-safe provenance metadata:** Preserve subject, session, run, task, and HED version metadata.
4. **Planned GSoC 2027 scope:** EEGDash/Braindecode adapters, PyNWB `ndx-hed` support, PyTorch Geometric event graphs, and canonical text prompts.

## Quickstart

```bash
git clone https://github.com/Rahuldrabit/hed2ml.git
cd hed2ml
pip install -e ".[dev]"
python examples/quickstart.py
pytest
```

## License

MIT
