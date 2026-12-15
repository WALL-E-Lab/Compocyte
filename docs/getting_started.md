## Installation

For most users, we suggest making use of our prepared Docker image. This comes with all required dependencies for standard use cases.

### Docker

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
Your files will then be accessible inside the container at /data.

### Manual installation

Alternatively, create a Python >= 3.12 environment using micromamba/conda and install only the Compocyte profile you need (see the **Installing Compocyte** guide in `docs/INSTALL.md` for all modular extras):

```bash
micromamba create -n compocyte python=3.12
micromamba activate compocyte

# Pick the profile that fits your task:
pip install Compocyte                  # Minimal: sklearn (LogisticRegression / DummyClassifier)
pip install "Compocyte[pretrained]"    # Pretrained PBMC / TIL classifiers (DenseTorch)
pip install "Compocyte[train]"         # Train DenseTorch classifiers from scratch

# Or install the complete package (requires system graphviz for pygraphviz):
micromamba install -c conda-forge gcc gxx graphviz pygraphviz
pip install "Compocyte[all]"
```

## Pretrained model files

Pretrained Compocyte models are available on Zenodo (requires `Compocyte[pretrained]` or `Compocyte[all]`):
- [PBMC classifier 1.0](https://zenodo.org/records/19708295)
- [TIL classifier 1.0](https://zenodo.org/records/19707910)

They can also be loaded from within Compocyte the following way:
```python
import Compocyte
pbmc_hc = Compocyte.pretrained.pbmc_pretrained()
til_hc = Compocyte.pretrained.til_pretrained()
```

### Inference 

You can try out our pretrained models to infer cell type predictions on the included tumor-infiltrating leukocyte test dataset in the following way: 

```python
import Compocyte
from Compocyte.core.hierarchical_classifier import HierarchicalClassifier
from Compocyte.pretrained import til_pretrained, pbmc_pretrained

hc = til_pretrained()
adata = Compocyte.data.sample_data()
hc.load_adata(adata)

hc.predict_all_child_nodes('blood')  # auto-uses CUDA/MPS/CPU, or pass device='cuda' / 'cpu'
print(hc.adata.obs)
```
Because the prediction process is hierarchical in nature we need to specify the root node for our inference run.  Don't be confused by our choice of root node above. 

The fact that the TIL hierarchy starts with "blood" will be patched in future versions.

Alternatively you can do the same on the sample PBMC dataset included in scanpy.

```python
import scanpy as sc

hc = pbmc_pretrained()
adata = sc.datasets.pbmc3k()
hc.load_adata(adata)
hc.predict_all_child_nodes('Blood')
print(hc.adata.obs)
```

## Colab tutorials

Alternatively, refer to our tutorials on Google Colab.

[Using our pretrained Compocyte classifiers.](https://colab.research.google.com/drive/17pItBWQqf_ClAAzGch5o00dKlR13jEKL)

[Training a simple Compocyte classifier with PBMC data.](https://colab.research.google.com/drive/1IQTwwHSW9Q2UtnZ_ioA6Mhs9kkKgzYiY)