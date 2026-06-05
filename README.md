# GAEFeat

GAEFeat is a geometry-aware local feature matching project for robust image
correspondence under viewpoint, illumination, and scene-structure changes.

This repository contains the current public source tree and selected project
materials. I have been busy with graduation recently, so the repository is still
being organized. More complete code, examples, and documentation will be added
when time allows.

## Highlights

- Geometry-aware feature enhancement for local image matching.
- PyTorch implementation of the main model components.
- Training and evaluation entrypoints kept in the source tree for transparency.
- Selected visual material for method overview and qualitative inspection.

## Method Overview

![GAEFeat pipeline](./assert/gaefeat_pipeline.png)

## Preview

![GAEFeat preview](./assert/gaefeat_preview.gif)

## Architecture

![GAEFeat architecture](./assert/gaefeat_architecture.png)

## Repository Layout

- `models/`: model definition and inference wrapper.
- `loss/`: training loss implementation.
- `dataset/`: dataset loading and augmentation utilities.
- `evaluation/`: shared evaluation helpers.
- `tools/`: core evaluation helpers.
- `scripts/`: experiment launch helpers.
- `utils/`: supporting feature, geometry, and configuration utilities.
- `assert/`: public figures and preview assets.

## Installation

The codebase is Python/PyTorch based. A minimal environment can be prepared with:

```bash
pip install -r requirements.txt
```

Some optional components rely on external research projects and datasets. Their
locations are expected to be provided by environment variables or local paths
when those workflows are used.

## Usage

The repository includes source entrypoints for inference, training, and
evaluation-oriented workflows. Some workflows may require local datasets,
optional third-party components, or additional project files.

## Release Notes

See `RELEASE.md` for the current repository scope.

## Citation

If you reference GAEFeat in academic work, please cite the project using the
metadata in `CITATION.cff`. The citation entry will be updated when a paper,
preprint, or technical report is available.

## Acknowledgements

Parts of the dataset handling and optional teacher/backbone utilities build on
the local feature matching and geometric vision research ecosystem, including
MegaDepth/HPatches-style evaluation workflows and external projects such as
LoFTR, ALIKE, and Depth Anything V2. Please follow the licenses and citation
requirements of those upstream projects when using related components.
