from pathlib import Path

import torch

from hed2ml import HedEventCompiler

FIXTURE_DIR = Path(__file__).parent.parent / "examples" / "toy_bids_eeg"


def test_compile_events_shapes_and_artifact_mask() -> None:
    compiler = HedEventCompiler.from_bids_dataset_description(
        FIXTURE_DIR / "dataset_description.json"
    )
    compiled = compiler.compile_events(
        events_tsv=FIXTURE_DIR / "sub-01_task-demo_events.tsv",
        sidecar_json=FIXTURE_DIR / "task-demo_events.json",
        sfreq=250.0,
        n_samples=2500,
        subject_id="sub-01",
        task="demo",
    )

    assert isinstance(compiled.targets, torch.Tensor)
    assert compiled.targets.shape == (3, len(compiled.vocab))
    assert compiled.event_is_artifact.tolist() == [False, False, True]
    assert compiled.artifact_mask is not None
    assert compiled.artifact_mask.shape == (2500,)
    assert int(compiled.artifact_mask.sum().item()) == 100
    assert compiled.provenance["subject_id"] == "sub-01"
