# Codebase Organization for Multimodal Variant-Prediction Experiments

This document describes a practical software-engineering structure for the multimodal pathogenic-variant prediction project, with a focus on **reproducible experiments**, **leakage-aware evaluation**, **hard-negative mining**, and **clear separation of responsibilities**.

The main design principle is to organize the codebase around **experiment artifacts and boundaries**, not just around models.

---

## 1. Main Goal

The codebase should make it easy to answer questions like:

- Which dataset version was used?
- Which split produced this result?
- Which negative pool was used?
- Which features were enabled?
- Which model and training recipe produced this score?
- Can this exact run be reproduced later?

For this project, this is especially important because the dataset is extremely imbalanced, the negative pool is huge, and honest evaluation depends heavily on how splits and negatives are constructed.

---

## 2. Top-Level Repository Structure

```text
variant_multimodal/
├── README.md
├── pyproject.toml
├── configs/
│   ├── data/
│   ├── splits/
│   ├── model/
│   ├── train/
│   ├── eval/
│   ├── mining/
│   └── experiment/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   ├── features/
│   ├── sequences/
│   ├── splits/
│   └── artifacts/
├── src/
│   └── vmvp/
│       ├── data/
│       ├── features/
│       ├── sequence/
│       ├── models/
│       ├── fusion/
│       ├── training/
│       ├── evaluation/
│       ├── mining/
│       ├── interpret/
│       ├── utils/
│       └── cli/
├── scripts/
│   ├── prepare_dataset.py
│   ├── build_splits.py
│   ├── train.py
│   ├── evaluate.py
│   ├── mine_hard_negatives.py
│   ├── run_ablation.py
│   └── export_predictions.py
├── notebooks/
│   ├── exploratory/
│   └── figure_generation/
├── results/
│   ├── runs/
│   ├── reports/
│   ├── tables/
│   └── figures/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── smoke/
└── docs/
    ├── design/
    ├── experiment_protocols/
    └── data_cards/
```

---

## 3. Core Design Principle

Each experiment should be defined by a small set of explicit, versioned objects:

- **dataset version**
- **split version**
- **negative pool version**
- **feature set version**
- **model version**
- **training recipe version**
- **evaluation recipe version**

This avoids the common research-code problem where a metric exists but nobody can later tell exactly which preprocessing, split, or negative subset produced it.

---

## 4. Organize by Responsibility

### `src/vmvp/data/`

This module should handle only **dataset plumbing**.

Suggested contents:

```text
data/
├── schema.py
├── variant_record.py
├── loaders.py
├── dataset_tabular.py
├── dataset_sequence.py
├── dataset_multimodal.py
├── collators.py
├── samplers.py
└── split_registry.py
```

Responsibilities:

- loading variant coordinates, ref, alt, labels
- loading tabular annotations
- loading sequence windows
- loading split membership
- loading sample weights or grouping metadata

This layer should **not** contain model logic.

---

### `src/vmvp/features/`

This module should contain all **tabular feature processing**.

Suggested contents:

```text
features/
├── registry.py
├── preprocessing.py
├── imputation.py
├── scaling.py
├── selection.py
├── missingness.py
└── feature_sets.py
```

Every tabular feature configuration should be a named, versioned object.

Examples:

- `feature_set_v1_original26`
- `feature_set_v2_original26_plus_missing_indicators`
- `feature_set_v3_no_conservation`
- `feature_set_v4_epigenomic_only`

This makes feature ablations clean and paper-ready.

---

### `src/vmvp/sequence/`

This module should contain all **sequence-specific logic**.

Suggested contents:

```text
sequence/
├── reference.py
├── windowing.py
├── tokenization.py
├── refalt.py
├── pretrained_backbones.py
├── scratch_backbones.py
└── msa_optional.py
```

This is where the codebase should standardize sequence input designs such as:

- ref-only
- alt-only
- ref+alt paired input
- delta-style representations
- optional MSA-based inputs later

A clean internal representation might look like:

```python
SequenceExample = {
    "ref_seq": ...,
    "alt_seq": ...,
    "center_pos": ...,
    "mask": ...,
    "metadata": ...,
}
```

Because the project cares about preserving single-nucleotide resolution and explicit ref-vs-alt comparison, this module should be treated as a first-class subsystem.

---

### `src/vmvp/models/`

This folder should contain only **unimodal model definitions**.

Suggested contents:

```text
models/
├── tabular/
│   ├── mlp.py
│   ├── resnet.py
│   ├── tabm_wrapper.py
│   ├── tide_var_wrapper.py
│   └── linear_baselines.py
├── sequence/
│   ├── cnn.py
│   ├── transformer.py
│   ├── pretrained_adapter.py
│   └── heads.py
└── common/
    ├── losses.py
    ├── metrics.py
    └── calibration.py
```

Keep fusion out of this folder.

---

### `src/vmvp/fusion/`

This folder should contain only **multimodal fusion methods**.

Suggested contents:

```text
fusion/
├── early_concat.py
├── late_average.py
├── late_stacking.py
├── gated_fusion.py
├── cross_attention.py
├── moe.py
└── interfaces.py
```

This separation makes it much easier to compare:

- tabular-only
- sequence-only
- early fusion
- late fusion
- gated/main multimodal method

A useful interface is for the forward pass to return not only logits, but also modality-specific representations and fusion signals.

For example:

```python
class MultimodalPredictor(nn.Module):
    def forward(self, batch) -> dict:
        return {
            "logits": ...,
            "tabular_repr": ...,
            "sequence_repr": ...,
            "fusion_weights": ...,
            "aux": ...,
        }
```

That helps later with interpretability and debugging.

---

### `src/vmvp/training/`

This folder should contain **training orchestration**, not model definitions.

Suggested contents:

```text
training/
├── trainer.py
├── objectives.py
├── callbacks.py
├── checkpointing.py
├── early_stopping.py
├── logging.py
├── imbalance.py
└── schedulers.py
```

This is a good place to centralize class-imbalance handling, such as:

- weighted BCE
- focal loss
- class-balanced loss
- balanced mini-batches
- positive oversampling
- hard-negative curriculum

Keeping imbalance logic in one place makes controlled comparisons much easier.

---

### `src/vmvp/evaluation/`

This should be one of the most important modules in the project.

Suggested contents:

```text
evaluation/
├── runner.py
├── ranking_metrics.py
├── threshold_metrics.py
├── calibration.py
├── stratified.py
├── region_analysis.py
├── modality_analysis.py
├── error_analysis.py
├── leakage_checks.py
└── report_builder.py
```

This project should not optimize only for AUPRC.

The evaluation subsystem should make it easy to compute and export:

- AUROC
- AUPRC
- recall at fixed precision thresholds
- precision at top-k or top-n
- false positives per million negatives
- calibration curves, ECE, and Brier score
- score distributions by class
- region-stratified performance
- chromosome- or locus-holdout summaries
- modality disagreement analysis

The output should be both machine-readable and figure-friendly.

---

### `src/vmvp/mining/`

Hard-negative mining deserves its own subsystem.

Suggested contents:

```text
mining/
├── candidate_pool.py
├── score_mining.py
├── neighbor_mining.py
├── diversity_sampling.py
├── curriculum.py
└── manifests.py
```

Mining logic should not be hidden inside training scripts.

Every mined negative pool should record:

- parent model or run
- source negative universe
- mining rule
- selected size
- version/date
- deduplication information

This is important for auditability and reproducibility.

---

### `src/vmvp/interpret/`

Interpretability should also be a first-class subsystem.

Suggested contents:

```text
interpret/
├── sequence_attribution.py
├── tabular_attribution.py
├── modality_contribution.py
├── ism.py
├── counterfactuals.py
└── summaries.py
```

This module can later support:

- sequence attribution methods
- tabular feature attribution methods
- modality contribution summaries
- in-silico mutagenesis
- counterfactual analysis
- motif-level summaries

---

## 5. Use Configuration Composition

The project should use a config system such as Hydra, or something very similar, instead of giant one-off training scripts.

Suggested structure:

```text
configs/experiment/
├── tabular_tidevar.yaml
├── sequence_transformer_scratch.yaml
├── sequence_ntv2_frozen.yaml
├── fusion_late.yaml
├── fusion_gated.yaml
└── ablation_no_conservation.yaml
```

Example composed experiment:

```yaml
defaults:
  - data: mendelian_v1
  - splits: chromosome_holdout_v2
  - model: fusion_gated
  - train: balanced_bce_v1
  - eval: full_report_v1
  - mining: hardneg_v2
```

This makes runs easier to reproduce, compare, and document.

---

## 6. Version Data as an Artifact

The dataset should be treated like a software artifact, not as an implicit collection of files.

Suggested manifests:

```text
data/artifacts/
├── dataset_manifest_v1.yaml
├── split_manifest_chr_holdout_v2.yaml
├── negative_pool_background_v1.yaml
├── negative_pool_hard_v3.yaml
└── feature_manifest_v4.yaml
```

Each manifest should capture:

- source files
- filtering rules
- build script commit hash
- label counts
- chromosome counts
- class balance
- missingness summary

This matters especially because the benchmark setup is highly imbalanced and evaluation quality depends heavily on how negatives and splits are defined.

---

## 7. Standardize Run Outputs

Every run should produce a self-contained run directory.

Suggested structure:

```text
results/runs/<run_id>/
├── config_resolved.yaml
├── git_state.txt
├── dataset_manifest.yaml
├── split_manifest.yaml
├── metrics.json
├── predictions.parquet
├── calibration.csv
├── per_region_metrics.csv
├── error_slices.csv
├── checkpoints/
├── plots/
└── logs/
```

That way, every result can be traced back to its exact experiment definition.

---

## 8. Keep the CLI Thin

The command-line interface should be stable and lightweight.

Examples:

```bash
python scripts/prepare_dataset.py experiment=mendelian_v1
python scripts/build_splits.py splits=chromosome_holdout_v2
python scripts/train.py experiment=fusion_gated
python scripts/evaluate.py run_id=2026-03-10_001
python scripts/mine_hard_negatives.py source_run=2026-03-10_001
python scripts/run_ablation.py suite=fusion_core
```

The scripts should mostly parse config and call functions from `src/vmvp/...`.

---

## 9. Early Priorities

The first goal should not be maximum elegance. It should be **fast iteration with honest experiments**.

A strong first milestone is a codebase that supports:

1. tabular-only baseline
2. sequence-only baseline
3. late-fusion baseline
4. main gated-fusion model
5. chromosome/locus-aware split builder
6. hard-negative mining pipeline
7. evaluation report generator

Only after these are stable should the project expand to more advanced fusion, richer interpretability, or more elaborate dashboards.

---

## 10. Testing Strategy

Testing is especially important for the kinds of silent errors that are common in genomics and multimodal ML.

### Unit tests

Examples:

- ref/alt sequence extraction correctness
- split disjointness validation
- label loading consistency
- feature normalization behavior
- sampling ratio behavior

### Integration tests

Examples:

- one tiny end-to-end run from config to metrics
- hard-negative mining output validation
- prediction export and reload
- calibration report generation

### Smoke tests

Examples:

- every main config launches
- every model can run a single forward pass
- every CLI entry point runs on a toy example

---

## 11. Important Architectural Rule

Do **not** build a giant monolithic dataset object that computes everything on the fly.

Instead:

- preprocessing builds artifacts
- dataset loaders read artifacts
- models consume already-standardized tensors

This has several benefits:

- stronger reproducibility
- faster training
- easier debugging
- cleaner ablations
- lower risk of silent train/eval mismatches

---

## 12. Minimum Viable First Implementation

A good first implementation could start with this simplified structure:

```text
src/vmvp/
├── data/
├── features/
├── sequence/
├── models/
├── fusion/
├── training/
├── evaluation/
└── utils/
```

And initially implement only the most essential files:

- `dataset_tabular.py`
- `dataset_sequence.py`
- `dataset_multimodal.py`
- `split_registry.py`
- `tabular/mlp.py`
- `sequence/transformer.py`
- `fusion/late_average.py`
- `fusion/gated_fusion.py`
- `trainer.py`
- `ranking_metrics.py`
- `calibration.py`
- `error_analysis.py`

This is enough to start producing serious baseline results without overbuilding the framework.

---

## 13. Final Recommendation

The repository should be organized primarily around these four nouns:

- **artifacts**
- **splits**
- **runs**
- **reports**

That is a better fit for this project than organizing mainly around models or notebooks, because the real challenge is not only to train a predictor, but to manage a large number of **multimodal, heavily imbalanced, leakage-sensitive experiments** in a way that survives paper writing and reviewer scrutiny.

---

## 14. Suggested Next Step

The natural next step is to convert this document into a **concrete starter repository skeleton** with:

- actual folder creation
- starter Python interfaces
- config templates
- manifest schemas
- a thin experiment runner

That would turn the design into something directly implementable.
