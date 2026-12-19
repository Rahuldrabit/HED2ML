from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hed.models import HedString, Sidecar, TabularInput
from hed.schema import load_schema_version

DEFAULT_ARTIFACT_ANCESTORS = ("Artifact", "Biological-artifact", "Non-biological-artifact")


@dataclass
class CompiledEvents:
    """Compiled semantic event tensors and sample-level quality metadata."""

    targets: torch.Tensor
    vocab: list[str]
    onsets_sec: torch.Tensor
    durations_sec: torch.Tensor
    artifact_mask: torch.Tensor | None
    event_is_artifact: torch.Tensor
    hed_strings_long: list[str]
    provenance: dict[str, str | float | list[str]] = field(default_factory=dict)


class HedEventCompiler:
    """Compile BIDS events.tsv + events.json HED annotations into PyTorch tensors."""

    def __init__(self, hed_version: str | list[str] = "8.4.0", xml_folder: str | None = None):
        self.hed_version = hed_version
        self.schema = load_schema_version(hed_version, xml_folder=xml_folder)

    @classmethod
    def from_bids_dataset_description(
        cls,
        dataset_description_path: str | Path,
        xml_folder: str | None = None,
    ) -> HedEventCompiler:
        desc = json.loads(Path(dataset_description_path).read_text(encoding="utf-8"))
        hed_version = desc.get("HEDVersion", "8.4.0")
        return cls(hed_version=hed_version, xml_folder=xml_folder)

    @staticmethod
    def _expand_ancestors(long_tag: str) -> list[str]:
        clean = long_tag.strip()
        if not clean:
            return []
        parts = [part for part in clean.split("/") if part]
        return ["/".join(parts[:index]) for index in range(1, len(parts) + 1)]

    @staticmethod
    def _is_artifact_tag(
        long_tag: str,
        artifact_keywords: Iterable[str] = DEFAULT_ARTIFACT_ANCESTORS,
    ) -> bool:
        tokens = [token.lower() for token in long_tag.split("/") if token]
        if any(keyword.lower() in tokens for keyword in artifact_keywords):
            return True
        return any("artifact" in token for token in tokens)

    def _assemble_long_strings(
        self,
        events_tsv: Path,
        sidecar_json: Path | None,
    ) -> tuple[pd.DataFrame, list[str]]:
        sidecar = Sidecar(str(sidecar_json), name=sidecar_json.name) if sidecar_json else None
        tabular = TabularInput(file=str(events_tsv), sidecar=sidecar, name=events_tsv.name)
        df = tabular.dataframe.copy()

        assembled = tabular.assemble()
        if isinstance(assembled, pd.DataFrame):
            if assembled.shape[1] == 0:
                assembled_entries: Iterable[object] = []
            else:
                assembled_entries = assembled.iloc[:, 0].tolist()
        else:
            assembled_entries = assembled

        long_strings: list[str] = []
        for raw_entry in assembled_entries:
            text = (
                ""
                if raw_entry is None
                or (isinstance(raw_entry, float) and np.isnan(raw_entry))
                else str(raw_entry).strip()
            )
            if not text or text.lower() == "n/a":
                long_strings.append("")
                continue
            hed_obj = HedString(text, self.schema)
            long_strings.append(hed_obj.get_as_form("long_tag"))
        return df, long_strings

    def compile_events(
        self,
        events_tsv: str | Path,
        sidecar_json: str | Path | None = None,
        *,
        vocab: list[str] | None = None,
        sfreq: float | None = None,
        n_samples: int | None = None,
        subject_id: str | None = None,
        session_id: str | None = None,
        task: str | None = None,
        include_ancestors: bool = True,
    ) -> CompiledEvents:
        events_path = Path(events_tsv)
        sidecar_path = Path(sidecar_json) if sidecar_json is not None else None
        df, long_strings = self._assemble_long_strings(events_path, sidecar_path)

        onsets = pd.to_numeric(df["onset"], errors="coerce").fillna(0.0).to_numpy(
            dtype=np.float32
        )
        if "duration" in df.columns:
            durations = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0).to_numpy(
                dtype=np.float32
            )
        else:
            durations = np.zeros_like(onsets)

        event_labels: list[set[str]] = []
        event_is_artifact = np.zeros(len(long_strings), dtype=bool)
        discovered_labels: set[str] = set()

        for index, hed_long in enumerate(long_strings):
            labels: set[str] = set()
            if hed_long:
                hed_obj = HedString(hed_long, self.schema)
                for tag in hed_obj.get_all_tags():
                    tag_long = getattr(tag, "long_tag", None) or str(tag)
                    if self._is_artifact_tag(tag_long):
                        event_is_artifact[index] = True
                    expanded = (
                        self._expand_ancestors(tag_long)
                        if include_ancestors
                        else [tag_long]
                    )
                    labels.update(expanded)
            event_labels.append(labels)
            discovered_labels.update(labels)

        final_vocab = sorted(discovered_labels) if vocab is None else list(vocab)
        label_to_index = {label: index for index, label in enumerate(final_vocab)}

        target_matrix = np.zeros(
            (len(event_labels), len(final_vocab)),
            dtype=np.float32,
        )
        for row_index, labels in enumerate(event_labels):
            for label in labels:
                if label in label_to_index:
                    target_matrix[row_index, label_to_index[label]] = 1.0

        artifact_mask: torch.Tensor | None = None
        if sfreq is not None and n_samples is not None:
            mask = np.zeros(n_samples, dtype=bool)
            for index, is_artifact in enumerate(event_is_artifact):
                if not is_artifact:
                    continue
                start = max(0, int(np.floor(onsets[index] * sfreq)))
                end_sec = onsets[index] + max(durations[index], 1.0 / sfreq)
                end = min(n_samples, int(np.ceil(end_sec * sfreq)))
                if start < end:
                    mask[start:end] = True
            artifact_mask = torch.from_numpy(mask)

        provenance: dict[str, str | float | list[str]] = {
            "hed_version": self.hed_version,
            "events_file": events_path.name,
            "sidecar_file": sidecar_path.name if sidecar_path else "",
            "subject_id": subject_id or "",
            "session_id": session_id or "",
            "task": task or "",
        }
        if sfreq is not None:
            provenance["sfreq"] = float(sfreq)

        return CompiledEvents(
            targets=torch.from_numpy(target_matrix),
            vocab=final_vocab,
            onsets_sec=torch.from_numpy(onsets),
            durations_sec=torch.from_numpy(durations),
            artifact_mask=artifact_mask,
            event_is_artifact=torch.from_numpy(event_is_artifact),
            hed_strings_long=long_strings,
            provenance=provenance,
        )
