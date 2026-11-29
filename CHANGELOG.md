# Changelog

All notable changes to EBM-OphMAS are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- `ebm_ophmas/S_MODEL_API/`: the optional imaging interface (FLAIR + Dify
  workflow) and all imaging references in the central host, self-reflection
  prompts and the single-case example. The manuscript imaging experiment used
  the proprietary VisionUnite model, which is not redistributed here.
- `evaluation/`: evaluation and statistics scripts are no longer part of this
  repository; the release now contains the system code only.

### Changed

- HPO semantic-match threshold default aligned to the manuscript (75).
- Preliminary-diagnosis reasoning temperature aligned to the manuscript (0.1).
- Removed unreported LLM sampling parameters (`top_p`, `presence_penalty`) from
  the differential-diagnosis helper.
- GRADE evidence priority unified to "clinical guideline / expert consensus >
  high > moderate > low > very low"; guideline weight set to 1.0.
- Prompt documentation clarified: the `.txt` files under `prompts/` are reference
  copies kept in sync with the inline runtime prompts and the manuscript SI.

## [0.1.0] - 2026-11-09

### Added

- First public release of the EBM-OphMAS pipeline as a single generic version.
- `ebm_ophmas/`: central host agent, HPO phenotype-analysis agent, knowledge
  tools (academic literature, case finder, patient-profile extractor, web
  search), ophthalmic differential-diagnosis agent with knowledge-graph disease
  matching, and an optional imaging interface (`S_MODEL_API`).
- `prompts/`: prompt templates S1–S7 (phenotype extraction, patient profile,
  candidate generation, differential analysis, central adjudication, baseline,
  LLM judge), numbered as in the manuscript Supplementary Information.
- `evaluation/`: Hit@k, label-level micro precision/recall/F1, paired McNemar
  (Edwards correction / exact binomial), case-level paired bootstrap,
  Benjamini–Hochberg adjustment, Wilcoxon signed-rank with Cohen's d_z,
  ICC(2,1)/ICC(2,k), Gwet AC2.
- `scripts/`: HPO data download, HPO table structuring, and knowledge-graph
  retrieval-table construction.
- `data/examples/`: synthetic format examples for the case repository and the
  knowledge-graph node/relation tables.
- Apache-2.0 licensing, bilingual documentation, and this repository scaffold.

### Notes

- No real patient data and no internal knowledge-graph data are included.
- The LLM core is supplied by the user (any OpenAI-compatible endpoint).
- Model weights for the optional imaging channel are not included.
