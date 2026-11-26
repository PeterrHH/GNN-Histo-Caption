# Pool-GraphCap

**Enhancing Histopathology Report Generation with Position-Aware Top-K Pooling in Graph Neural Networks**

Honours Thesis, School of Computer Science and Engineering, UNSW Sydney (2024)
Author: Pengxuan Huang · Supervisors: Prof. Erik Meijering, Dr. Dadong Wang

---

## Overview

When a pathologist diagnoses a tissue sample, they also write a report describing *what they saw*: how the cells look, how crowded they are, and whether certain features are present. These reports explain the diagnosis, but writing them by hand takes a lot of time.

**Pool-GraphCap** generates these descriptive reports automatically from histopathology images. It models an image as a **graph of cells and tissues** rather than a grid of pixels. This lets the model reason about the biological structures pathologists actually look at.

## The Problem

Automatic report generation for pathology images is still at an early stage. Existing approaches have three main limitations:

1. **CNN-based encoders ignore structure.** Convolutional networks look at local pixel patches. They do not explicitly capture how cells and tissues relate to one another.
2. **Cell-only graphs miss tissue context.** Earlier graph-based captioning models (e.g. GNNFormer) only use cells as nodes. They miss tissue-level information such as the tumour and stromal microenvironment.
3. **Large cell graphs are costly and overfit.** A single image can contain thousands of nuclei. Processing every node is expensive and makes it harder for the model to focus on what matters.

## Our Approach

Pool-GraphCap addresses these limitations with two contributions:

- **Hierarchical graph representation for captioning.** This is the first work to apply a combined cell + tissue graph (following HACT-Net) to histopathology report generation. Tissue features are added to the cells they contain, so the cell graph stays the main source of detail and tissue information adds context.
- **Position-aware Top-K pooling.** This is a trainable pooling layer that decides which cell nodes to keep. It scores each node by its **visual features** and by its **spatial position**, including its distance to neighbouring cells. As a result, the kept nodes are informative *and* spread across the image, rather than clustered in one region.

### Pipeline

```
                  ┌──────────────────────────┐
                  │ Global Feature Extractor │──┐
                  │      (ResNet-34)         │  │      ┌──────────────┐
 Pathology  ──────┤                          │  ├─(+)──┤ LSTM Decoder ├──▶ Generated report
   image          │ Graph Feature Extractor  │  │      └──────────────┘
                  │ (Cell + Tissue GNN with  │──┘      ┌──────────────┐
                  │  position-aware pooling) │    └────┤  Classifier  ├──▶ Cancer grade
                  └──────────────────────────┘         └──────────────┘
```

1. **Graph construction.** Nuclei are detected with HoVer-Net to build a *cell graph*. Superpixels are merged into tissue regions to build a *tissue graph*. An assignment matrix links each cell to its tissue.
2. **Graph encoding.** Both graphs are processed with Graph Isomorphism Network (GIN) layers. After each layer, tissue features are added to their cells, and the cell graph is pooled to keep the top 60% of nodes.
3. **Report generation.** The graph embedding is concatenated with a global ResNet-34 image embedding and passed to a 2-layer LSTM decoder, which writes the report. A shared linear classifier predicts the bladder cancer grade.

For full details, see the thesis.

## Dataset

Experiments use the **NMI-WSI** bladder cancer dataset ([Zhang et al., *Nature Machine Intelligence*, 2019](https://www.nature.com/articles/s42256-019-0052-1)), available [here](https://figshare.com/projects/nmi-wsi-diagnosis/61973).

| Property | Value |
|---|---|
| Image tiles | 4,253 (1024 × 1024 px) from 221 whole-slide images |
| Reports per image | 5, each describing nuclear pleomorphism, cell crowding, polarity, mitosis and nucleoli |
| Grade labels | Normal / insufficient information, low grade, high grade |
| Split used | 2,364 train · 889 validation · 1,000 test |

The original dataset provides only train and test splits. We split the original test set into validation (889) and test (1,000).

## Results

Results are the mean ± standard deviation over 5 random test splits.

### Report generation

| Metric | MDNet | GNNFormer | **Pool-GraphCap** |
|---|---|---|---|
| BLEU-1 | 80.9 ± 0.8 | 83.0 ± 0.9 | **81.7 ± 0.8** |
| BLEU-4 | 55.9 ± 1.2 | 60.8 ± 1.1 | **56.5 ± 0.9** |
| ROUGE-L | 59.4 ± 0.9 | 63.1 ± 0.9 | **59.6 ± 0.8** |
| METEOR | 33.4 ± 0.7 | 36.1 ± 0.5 | **34.3 ± 0.5** |
| CIDEr | 82.9 ± 4.5 | 126.9 ± 3.1 | **84.1 ± 4.1** |
| SPICE | 35.3 ± 1.1 | 40.9 ± 0.4 | **37.4 ± 0.7** |
| Parameters | 21M | 40M | **27M** |

Pool-GraphCap outperforms MDNet, a model of similar size with a similar LSTM decoder, on every metric. GNNFormer scores higher but uses a full Transformer encoder–decoder with about 1.5× the parameters. Pool-GraphCap therefore offers a lighter option that is better suited to small datasets and limited compute.

### Effect of position-aware pooling

| Metric | No pooling | 80% (no position) | 60% (no position) | 80% (position) | **60% (position)** |
|---|---|---|---|---|---|
| BLEU-4 | 52.5 | 54.0 | 54.6 | 55.2 | **56.5** |
| CIDEr | 69.9 | 73.8 | 74.4 | 77.8 | **84.1** |
| SPICE | 34.2 | 33.6 | 34.3 | 35.2 | **37.4** |

Pooling improves results over no pooling, and adding positional information gives a further gain at both pooling ratios. Further ablations, covering the GNN layer type (GIN vs. GCN vs. GraphSAGE) and the direction of cell–tissue fusion, are reported in Chapter 5 of the thesis.

## Repository Structure

```
GNN-Histo-Caption/
├── histocartography/           # Git submodule: graph-building toolkit (fork)
└── main/
    ├── config/config.yaml      # Paths and hyperparameters
    ├── split_data.py           # Create train / eval / test splits
    ├── graph_generation.py     # Build cell graphs, tissue graphs, assignment matrices
    ├── dataloader.py           # Dataset and batching
    ├── train.py                # Training entry point
    ├── eval.py                 # Evaluation on the test set
    ├── evaluation.py           # Captioning metrics (BLEU, ROUGE, METEOR, CIDEr, SPICE)
    └── models/
        ├── Graph_Model.py      # Hierarchical GNN encoder
        ├── Pooling.py          # Position-aware Top-K pooling
        ├── GlobalFeatureExtractor.py
        ├── LSTM2.py            # LSTM report decoder
        └── Classifier.py       # Cancer-grade classifier
```

## Getting Started

### 1. Installation

```bash
git clone --recurse-submodules https://github.com/PeterrHH/GNN-Histo-Caption.git
cd GNN-Histo-Caption/main
pip install -r requirements.txt
```

### 2. Prepare the dataset

Download NMI-WSI and arrange it as follows:

```
Report/
├── Images/                  # all image tiles
├── train_annotation.json
└── test_annotation.json
```

Split the original test set into validation and test sets:

```bash
python split_data.py --dataset_path /path/to/Report
```

This creates `Images/{train,eval,test}/` and `eval_annotation.json`.

### 3. Build graphs

```bash
python graph_generation.py
```

This builds a cell graph, a tissue graph and an assignment matrix for every image. The input and output folders are currently set at the bottom of `graph_generation.py`, so edit them to match your environment first.

### 4. Train and evaluate

Set the dataset, graph and model-save paths in `config/config.yaml`, then run:

```bash
python train.py --phase train --config_path config/config.yaml
python eval.py
```

## Citation

```bibtex
@thesis{huang2024poolgraphcap,
  title  = {Pool-GraphCap: Enhancing Histopathology Report Generation with
            Position-Aware Top-K Pooling in GNN},
  author = {Huang, Pengxuan},
  school = {University of New South Wales},
  type   = {Honours Thesis},
  year   = {2024}
}
```

## Acknowledgements

Graph construction builds on [HACT-Net](https://arxiv.org/abs/2102.11057) and the [histocartography](https://github.com/histocartography/histocartography) library. We thank the authors of the NMI-WSI dataset for making it publicly available.
