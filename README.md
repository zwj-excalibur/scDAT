# scDAT

**Decoupled Domain-Adversarial Transformer Learning for Single-Cell RNA-Seq Annotation and Batch Correction**

[PANC8 notebook](main.ipynb) · [Architecture](#architecture) · [Quick start](#quick-start) · [Results](#results) · [Repository layout](#repository-layout)

scDAT transfers cell-type labels from an annotated reference to cells measured on other sequencing platforms. It produces a cell-type prediction for each target cell and a shared embedding for comparing cells across batches.

This repository contains the **PANC8 example** from the study. The [notebook](main.ipynb) takes a preprocessed expression matrix through training, annotation, evaluation and UMAP visualization. Target cell-type annotations are reserved for evaluation.

## Architecture

[![scDAT architecture with source and target branches, private and shared encoders, reconstruction, domain alignment and cell-type alignment](docs/architecture.png)](docs/architecture.png)

The upper branch processes target cells and the lower branch processes source cells. Both use the same shared encoder, classifier and decoder. Each domain also has a private encoder.

### Key ideas

1. **Learn combinations of gene expression.** A cell type can be easier to recognize from several genes expressed together than from any one marker. The encoder projects the full expression profile into learned tokens. Each token can combine information from many genes. Self-attention lets the model interpret each pattern in the context of the others.
2. **Separate annotation from reconstruction.** The classifier receives only the shared embedding. The decoder reconstructs the expression profile from the sum of the shared and domain-specific embeddings. This gives the model a separate path for platform-specific variation that helps reconstruction.
3. **Align datasets at two levels.** A domain discriminator with gradient reversal encourages the shared encoder to reduce platform differences. Within each cell type, the model aligns source class centers with target centroids estimated from pseudo-labels. This second step helps preserve distinctions between cell types during batch correction.

### Inside the Transformer

![The encoder projects gene expression into learned tokens, prepends a class token and applies two Transformer layers](docs/transformer.png)

For PANC8, each encoder maps **4,000 genes** to **500 tokens** of width 100. A learnable `[CLS]` token brings the sequence length to 501. Two Transformer layers with four attention heads each update the sequence. The final `[CLS]` vector gives a 100-dimensional cell embedding.

The training objective also uses a difference loss to separate shared and private features, virtual adversarial training (VAT) to encourage stable predictions and batch nuclear-norm maximization (BNM) to promote diverse target predictions. See [model.py](scdat/model.py), [losses.py](scdat/losses.py) and [training.py](scdat/training.py).

## Quick start

Use Python 3.10 and run the following commands from the repository root. The example was tested with an NVIDIA RTX A4000 (16 GB). A CUDA-enabled PyTorch installation is recommended for the full run.

```bash
git clone https://github.com/zwj-excalibur/scDAT.git
cd scDAT
conda create -n scdat python=3.10 -y
conda activate scdat
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
python -m jupyterlab main.ipynb
```

Open [main.ipynb](main.ipynb) with the environment above. For a first run, execute the cells in order, including the setup cell. The notebook uses relative paths.

| Section | What it does |
| --- | --- |
| 1. Data | Loads the compressed PANC8 matrix and splits the cells by sequencing platform. |
| 2. Training | Trains for 6,000 updates with 50 source and 50 target cells per update. |
| 3. Export | Loads the selected weights, restores the original cell order and saves predictions and embeddings. |
| 4. Evaluation | Computes target classification metrics and joint embedding scores. |
| 5. Visualization | Fits UMAP once and colors the same coordinates by platform and annotated cell type. |

### Data and checkpoint selection

The [PANC8 data](data/panc8/) contain 14,890 cells across 13 cell types and five sequencing platforms. The input is a compressed AnnData file derived from the PANC8 collection in [SeuratData](https://github.com/satijalab/seurat-data).

| Domain | Platforms | Cells | Use |
| --- | --- | ---: | --- |
| Source | CEL-Seq, CEL-Seq2 | 3,289 | Labeled training and checkpoint selection |
| Target | Smart-seq2, Fluidigm C1, inDrop | 11,601 | Unlabeled adaptation and final evaluation |

## Results

The following values come from a local run of the PANC8 notebook. The classifier correctly labeled **11,388 of 11,601 target cells**.

| Target accuracy | Weighted F1 | Weighted precision | Balanced accuracy |
| ---: | ---: | ---: | ---: |
| 98.16% | 98.16% | 98.17% | 93.75% |

| Cell-type silhouette | iLISI | Equally weighted mean |
| ---: | ---: | ---: |
| 0.8452 | 0.3905 | 0.6178 |

The silhouette score measures cell-type separation. iLISI measures local batch mixing. Both use the shared embeddings of all 14,890 cells before UMAP projection.

### PANC8 before and after batch correction

#### Before correction · Original PANC8 UMAP

| Sequencing platform | Annotated cell type |
| :---: | :---: |
| [![Original PANC8 UMAP by platform](docs/panc8-raw-platform.png)](docs/panc8-raw-platform.png) | [![Original PANC8 UMAP by cell type](docs/panc8-raw-cell-type.png)](docs/panc8-raw-cell-type.png) |
| ![Platform legend](docs/panc8-raw-platform-legend.svg) | ![Cell-type legend](docs/panc8-raw-cell-type-legend.svg) |

#### After correction · scDAT embedding

The original plots and the notebook use different cell-type palettes. Refer to each plot’s legend when comparing clusters.

[![PANC8 UMAP colored by sequencing platform on the left and annotated cell type on the right](docs/panc8-umap.png)](docs/panc8-umap.png)

## Repository layout

```text
scDAT/
├── main.ipynb                  # PANC8 workflow
├── requirements.txt            # Python dependencies
├── progress.pyw                # Optional Windows training monitor
├── scdat/
│   ├── __init__.py
│   ├── model.py                # Encoders, decoder, classifier and discriminator
│   ├── losses.py               # Reconstruction, alignment and regularization
│   ├── training.py             # PANC8 configuration and optimization loop
│   └── lr_schedule.py          # Learning-rate schedule
├── data/panc8/
│   ├── panc8.h5ad              # Compressed cell-by-gene matrix and metadata
│   ├── cell_labels.csv         # Cell-type mapping
│   └── batch_labels.csv        # Sequencing-platform mapping
├── docs/                       # Architecture and example figures
├── README.md
└── results/                    # Created by the notebook
```

### Output files

The default output directory is `results/panc8_source_train_6000/`. A new run with the same settings writes to the same directory. Change `out` in the setup cell to keep runs separate.

| File | Contents |
| --- | --- |
| `best.pt`, `last.pt` | Selected and final weights of the shared encoder and classifier |
| `loss.csv`, `checkpoints.csv` | Loss history and source training accuracy at each selection step |
| `predictions.csv` | Cell IDs, platforms, annotations and predictions for target cells |
| `embedding.h5ad` | Shared embeddings and metadata for all cells |
| `metrics.csv` | Classification and embedding metrics |
| `umap.csv`, `umap.png` | Two-dimensional coordinates and the two-panel UMAP plot |

