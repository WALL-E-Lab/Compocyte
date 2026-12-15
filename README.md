# Compocyte

<strong>Compocyte</strong> is a composite classifier for modular hierarchical cell type annotation of single cell data. Using Compocyte you can build different hierarchical classifier architectures following a local classifier per parent node approach. Local classifiers are built around PyTorch, scikit-learn, CatBoost, or custom plugins registered via entry points. Local classifiers can be individually modified to account for alterations in classification taxonomies or selectively improve specific annotations in human-in-the-loop approaches. While Compocyte has been primarily developed for single cell RNA sequencing data, it can also be used with other single cell data compatible with the AnnData and scanpy packages.

<strong>If you use Compocyte please cite our [preprint](https://doi.org/10.64898/2026.05.30.728980)</strong> 
<br>

## What's new in Compocyte v2

- **Modular, multi-layer installation**: install only the minimal scikit-learn core, the lightweight pretrained-model runtime (`Compocyte[pretrained]`), neural training (`Compocyte[train]`), individual backends (`[boosted]`, `[trees]`, `[atlas]`, `[tutorials]`), or the complete package (`Compocyte[all]`).
- **Accelerated CPU & GPU inference and training**: automatic CUDA/MPS/CPU device resolution, exact fast sparse/dense row robust scaling, vectorized Monte Carlo dropout, level-parallel hierarchy traversal, and `DummyClassifier` fast-path.
- **Atlas-scale training (>500k cells)**: sparse batch DataLoader, adaptive memory/thread budgeting (`COMPOCYTE_MAX_THREADS`, `COMPOCYTE_MAX_RAM_FRACTION`), and fork-safe parallel training.
- **Plugin classifier registry**: extensible `compocyte.classifiers` entry-point discovery without eagerly importing unused heavy backends.

## Installation

Compocyte v2 requires **Python >= 3.12**. You can install only the parts you need via optional extras, or install the full package via pip or Docker. See [docs/INSTALL.md](docs/INSTALL.md) for full details (including GPU/CPU PyTorch options and system dependencies).

### Modular pip installation

| What you want to do | Install command | Included extras |
|---|---|---|
| Minimal install (sample data + `LogisticRegression` / `DummyClassifier`) | `pip install Compocyte` | `anndata`, `scanpy`, `scikit-learn`, `pooch` |
| **Pretrained models** (PBMC / TIL inference) | `pip install "Compocyte[pretrained]"` | `torch` (alias for `Compocyte[torch]`) |
| **Train `DenseTorch` models** from scratch | `pip install "Compocyte[train]"` | `torch`, `balanced-loss` |
| Gradient-boosted tree nodes (`BoostedTrees`) | `pip install "Compocyte[boosted]"` | `catboost` |
| Ontology hierarchies (`cytopus`) | `pip install "Compocyte[trees]"` | `cytopus` |
| Atlas-scale helpers & hierarchy plotting | `pip install "Compocyte[atlas]"` | `dask`, `leidenalg`, `pygraphviz` |
| Colab metacell tutorials | `pip install "Compocyte[tutorials]"` | `SEACells` |
| **Full Compocyte** (all backends & helpers) | `pip install "Compocyte[all]"` | everything |

You can also combine extras (e.g. `pip install "Compocyte[pretrained,trees]"`). If you install `[atlas]` or `[all]`, install system Graphviz headers first:

```bash
micromamba create -n compocyte python=3.12
micromamba activate compocyte
micromamba install -c conda-forge gcc gxx graphviz pygraphviz
pip install "Compocyte[all]"
```

### Docker

For an all-in-one environment with every dependency preinstalled:

1. Pull the image.
```bash
docker pull chbeltz/compocyte:latest
```
2. Start an interactive container.
```bash
docker run -it --rm chbeltz/compocyte:latest bash
```

If you want to work with your own data, mount a local directory into the container:
```bash
docker run -it --rm \
  -v /path/to/your/data:/data \
  chbeltz/compocyte:latest bash
```
Your files will then be accessible inside the container at `/data`.

## Pretrained model files

Pretrained Compocyte models are available on Zenodo (requires `pip install "Compocyte[pretrained]"` or `"Compocyte[all]"`):
- [PBMC classifier 1.0](https://zenodo.org/records/19708295)
- [TIL classifier 1.0](https://zenodo.org/records/19707910)

They can be downloaded and applied directly from within Compocyte (automatically using GPU when available, or pass `device='cpu'` / `device='cuda'`):
```python
import Compocyte

pbmc_hc = Compocyte.pretrained.pbmc_pretrained()  # root node: 'Blood'
til_hc = Compocyte.pretrained.til_pretrained()    # root node: 'blood'

adata = Compocyte.data.sample_data()
til_hc.load_adata(adata)
til_hc.predict_all_child_nodes('blood')  # or device='cuda', batch_size=8192
```

## Interactive Colab tutorials

Alternatively, refer to our tutorials on Google Colab.

Learn how to label your data using pretrained models [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WALL-E-Lab/Compocyte/blob/colab_with_cytopus/colab_tutorials/02_pretrained_classifiers.ipynb)

Learn how to train a Compocyte classifier [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WALL-E-Lab/Compocyte/blob/colab_with_cytopus/colab_tutorials/01_training_PBMC_classifier.ipynb)


## Getting started

For a quick dive into using Compocyte to label single-cell data, refer to our [Getting started](https://compocyte.readthedocs.io/en/latest/tutorials/getting_started.html) on readthedocs. There, you can also find tutorials to help you make full use of Compocyte's features.

## Citation

When using our pretrained classification models, please cite the Zenodo publications above.

When using Compocyte, please cite our publication (DOI will be provided shortly).
