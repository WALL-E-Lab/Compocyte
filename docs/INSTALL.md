# Installing Compocyte

Compocyte v2 uses a **modular, multi-layer** package layout (Python >= 3.12).
Bare `pip install Compocyte` is deliberately **minimal** — only the importable
package plus scikit-learn (`LogisticRegression` / `DummyClassifier`) inference
and training. Heavier backends and helpers are opt-in extras so you can install
the full package, only the pretrained-model runtime, or just the components you
need:

| Profile / Task | Install command | What it adds |
|---|---|---|
| Minimal (bundled sample data, `LogisticRegression` / `DummyClassifier`) | `pip install Compocyte` | `anndata`, `scanpy`, `scikit-learn`, `pooch` |
| **Pretrained models** (PBMC & TIL classifiers via `DenseTorch`) | `pip install "Compocyte[pretrained]"` | `torch` (alias for `Compocyte[torch]`) |
| `DenseTorch` backend (inference / pretrained models) | `pip install "Compocyte[torch]"` | `torch` |
| **Train `DenseTorch` classifiers** from scratch | `pip install "Compocyte[train]"` | `torch`, `balanced-loss` |
| Train or apply `BoostedTrees` nodes | `pip install "Compocyte[boosted]"` | `catboost` |
| Class-balanced focal loss in `fit_torch` | `pip install "Compocyte[focal]"` | `balanced-loss` |
| Ontology knowledge base / custom hierarchies | `pip install "Compocyte[trees]"` | `cytopus` |
| Atlas-scale helpers, Leiden clustering, hierarchy plots | `pip install "Compocyte[atlas]"` | `dask`, `leidenalg`, `pygraphviz` (needs system `graphviz` / `graphviz-dev`) |
| Colab tutorials with metacells | `pip install "Compocyte[tutorials]"` | `SEACells` |
| **Full Compocyte** (everything; Docker/CI default) | `pip install "Compocyte[all]"` | all of the above + `dev` |
| Contributing / running tests | `pip install -e ".[dev,all]"` | `pytest`, `nbmake` |

Extras can be combined freely — for example, pretrained classifiers plus
ontology trees:

```bash
pip install "Compocyte[pretrained,trees]"
```

## Installing from GitHub or a local checkout

To install a specific profile directly from a Git branch (e.g. `package_v2`):

```bash
# Pretrained-only install
pip install "Compocyte[pretrained] @ git+https://github.com/WALL-E-Lab/Compocyte.git@package_v2"

# Full install
pip install "Compocyte[all] @ git+https://github.com/WALL-E-Lab/Compocyte.git@package_v2"
```

Or from a local clone:

```bash
pip install -e ".[pretrained]"   # or ".", ".[train]", ".[all]"
```

If you include `[atlas]` or `[all]`, install system Graphviz headers first:

```bash
# conda / micromamba
micromamba install -c conda-forge gcc gxx graphviz pygraphviz

# Debian / Ubuntu
sudo apt-get install -y gcc g++ graphviz graphviz-dev
```

## CPU and GPU support

- `DenseTorch` automatically resolves the best available device in order
  **CUDA > MPS > CPU** (`DenseTorch.resolve_device`), or you can pin
  `device='cuda'` / `device='cpu'` explicitly in `predict_all_child_nodes(...)`
  and training calls.
- To install a specific PyTorch build (e.g. a smaller CPU-only wheel or a
  specific CUDA runtime such as `cu118` / `cu124`), install PyTorch from the
  official PyTorch index matching your driver and then install Compocyte:
  ```bash
  # Example: CPU-only PyTorch wheels
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install Compocyte
  ```
- **GPU multiprocessing note**: when using
  `hc.train_all_child_nodes(parallelize=True, ...)` on GPU, avoid calling
  `torch.cuda.*` in the parent process before launching the training pool so
  forked worker processes initialize CUDA cleanly.
- **Resource budgeting**: parallel training respects `COMPOCYTE_MAX_THREADS`
  (default `16`) and `COMPOCYTE_MAX_RAM_FRACTION` (default `0.5`).

## Missing-backend errors

Instantiating a classifier or loading a pretrained model whose backend is not
installed raises an `ImportError` naming the exact extra, e.g.:

```text
ImportError: Pretrained Compocyte classifiers use DenseTorch and require the 'pretrained' (or 'torch') extra: pip install "Compocyte[pretrained]"
ImportError: BoostedTrees requires the 'boosted' extra: pip install "Compocyte[boosted]"
```

`import Compocyte` itself always succeeds on a minimal install; only touching
a missing backend raises.

## Plugin classifiers

Third-party classifiers can register under the
`compocyte.classifiers` entry-point group and are then usable by name in
`create_local_classifier(..., classifier_type='<name>')`. See
`src/Compocyte/core/models/registry.py`.
