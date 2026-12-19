# HED2ML

**A semantic event-to-tensor compiler and cross-dataset task harmonizer for BIDS/NWB + HED to PyTorch.**

> **Status:** Early RFC / Seed Prototype for **INCF Google Summer of Code (GSoC) 2027**
> **Looking for:** Feedback and co-mentors from the HED, BIDS, NWB (`ndx-hed`), and Braindecode/EEGDash communities.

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

## Minimal Example

```python
from hed2ml import HedEventCompiler

compiler = HedEventCompiler.from_bids_dataset_description(
    "examples/toy_bids_eeg/dataset_description.json"
)
batch = compiler.compile_events(
    events_tsv="examples/toy_bids_eeg/sub-01_task-demo_events.tsv",
    sidecar_json="examples/toy_bids_eeg/task-demo_events.json",
    sfreq=250.0,
    n_samples=2500,
    subject_id="sub-01",
    task="demo",
)

print("Vocabulary:", batch.vocab)
print("Targets shape:", batch.targets.shape)
print("Artifact mask sum:", batch.artifact_mask.sum())
```

## Roadmap (GSoC 2027)

- [x] Seed prototype: BIDS sidecar assembly, hierarchical multi-hot targets, sample-level artifact mask
- [ ] Phase 1: Full BIDS inheritance resolution, `Def`/`Def-expand` handling, NWB `TimeIntervals` (`ndx-hed`) reader
- [ ] Phase 2: HED-SCORE 2.0.0+ clinical/modulator tagging and provenance-preserving split checks
- [ ] Phase 3: Braindecode/EEGDash wrappers, PyG event graphs, text-prompt templates
- [ ] Phase 4: CPU/single-GPU tutorials for OpenNeuro and `hed-examples` datasets

## Contributing and AI Use Policy

See the GSoC 2027 discussions on [INCF NeuroStars](https://neurostars.org/c/gsoc/5) or open an issue here. Contributors may use AI assistants for learning and boilerplate if they disclose non-trivial AI assistance and take full authorship and verification responsibility for every submitted line.

## License

MIT
