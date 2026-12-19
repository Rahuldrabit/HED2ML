from pathlib import Path

from hed2ml import HedEventCompiler


def main() -> None:
    fixture_dir = Path(__file__).parent / "toy_bids_eeg"
    compiler = HedEventCompiler.from_bids_dataset_description(
        fixture_dir / "dataset_description.json"
    )
    compiled = compiler.compile_events(
        events_tsv=fixture_dir / "sub-01_task-demo_events.tsv",
        sidecar_json=fixture_dir / "task-demo_events.json",
        sfreq=250.0,
        n_samples=2500,
        subject_id="sub-01",
        task="demo",
    )

    print("HED vocab size:", len(compiled.vocab))
    print("Targets shape:", tuple(compiled.targets.shape))
    print("Event artifact flags:", compiled.event_is_artifact.tolist())
    if compiled.artifact_mask is not None:
        print("Masked artifact samples:", int(compiled.artifact_mask.sum().item()))
    print("Provenance:", compiled.provenance)


if __name__ == "__main__":
    main()
