# BBBP-CGIM


**BBBP-CGIM: Blood-brain barrier permeability prediction via contrastive geometry image modeling**

Abbas Mehrbaniyan, Eghbal Mansoori, Reza Tahmasebi, and Armin Pishehvar  
School of Electrical and Computer Engineering, Shiraz University

Paper: **Soon**

<sub>The paper link will be added after publication.</sub>

## Abstract

**Background**: Predicting whether compounds cross the blood–brain barrier (BBB) is important for central nervous system drug development, yet the potential of molecular images to encode structural and spatial information remains underexplored. We developed a contrastive geometry image model (CGIM) to learn geometry-aware molecular representations for BBB permeability prediction.

**Results**: CGIM was pretrained on two-dimensional views rendered from augmented three-dimensional structures of approximately 50,000 unlabeled PubChem molecules. The framework combined contrastive learning with scaffold-image reconstruction, pseudo-label classification for structural consistency, and TruncatedSVD component regression, and was then fine-tuned on the MoleculeNet BBBP, LightBBB, and B3DB datasets. Across five runs under scaffold-split evaluation, CGIM achieved mean ROC-AUC values of 72.53 ± 1.87%, 74.09 ± 1.90%, and 78.21 ± 1.01% on MoleculeNet BBBP, LightBBB, and B3DB, respectively. Corresponding PR-AUC values were 74.17 ± 2.33%, 86.57 ± 2.05%, and 88.11 ± 1.28%. CGIM achieved the highest mean performance on MoleculeNet BBBP and B3DB for both metrics, while remaining competitive on LightBBB. On the curated LightBBB–B3DB benchmark, CGIM achieved the highest mean ROC-AUC and PR-AUC of 78.93% and 82.27%, respectively. The complete objective performed best in ablation experiments. Gradient-weighted class activation maps primarily highlighted molecule-occupied regions and local substructures associated with predictions, including a hydrogen-bonding vicinal diol in a BBB-impermeable compound, consistent with known determinants of poor permeability.

**Conclusions**: Geometry-derived molecular images, combined with multi-task contrastive pretraining, constitute a complementary and effective representation-learning modality for BBB permeability prediction, offering improved predictive performance and chemically interpretable visual cues that can support hypothesis generation in central nervous system drug discovery.

### Model overview

![Overview of the BBBP-CGIM framework](docs/CGIM-Model.png)

## News!

- **GitHub repository initialized** — The datasets, exact benchmark splits, and pretrained checkpoints will be publicly accessible after publication.

## Environment setup

Python 3.10 or newer is required. A CUDA-capable GPU is recommended for pretraining and fine-tuning.

### Conda installation

Conda is recommended because RDKit and PyMOL are platform-dependent. From the repository root, create and activate the supplied environment:

```bash
conda env create -f environment.yml
conda activate bbbp-cgim
python -m pip install -e . --no-deps
```

The editable installation makes the `cgim` package importable while keeping the dependency versions defined in `environment.yml`.

### Pip installation

The project can also be installed in an existing Python environment. Install the training, evaluation, and molecular-rendering dependencies with:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[render]"
```

To use Grad-CAM, include the interpretation dependencies:

```bash
python -m pip install -e ".[render,plots]"
```

### Verify the installation

Run the following check before generating data or training a model:

```bash
python -c "import torch, rdkit, pymol; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

If CUDA is expected but reported as unavailable, install a PyTorch build compatible with the CUDA driver on the machine. All pipelines can still be run on CPU by passing `--device cpu`, although pretraining will be considerably slower.

## Data and pretrained model

### Processed datasets

🔥 The processed datasets and exact benchmark splits will be made publicly available after publication.

| Name | Download link | Description |
| --- | --- | --- |
| PubChem 50K | **Soon** | Pretraining CSV and rendered molecular images. Extract the files into `data/`. |
| MoleculeNet BBBP | **Soon** | Processed BBBP data and split information. Extract the files into `data/`. |
| LightBBB | **Soon** | Processed LightBBB data and split information. Extract the files into `data/`. |
| B3DB | **Soon** | Processed B3DB data and split information. Extract the files into `data/`. |
| LightBBB–B3DB (merged) | **Soon** | Merged benchmark data and exact training, validation, and test partitions. |

### Pretrained checkpoint

🔥 The pretrained CGIM encoder will be made publicly available after publication.

| Name | Download link | Description |
| --- | --- | --- |
| `best_3bpgim.pth` | **Soon** | Download the encoder and place it in `checkpoints/`. |

### Notes
**Datasets, split indices, and pretrained checkpoints will be publicly accessible after publication of the article.**

The processed PubChem50K dataset will be uploaded soon. Due to its large size and limited upload speeds, this may take some time. Thank you for your patience. In the meantime, the dataset generation scripts are available in this repository, allowing you to generate the dataset locally.


The default dataset locations and required columns are:

| Dataset name | CSV location | Required columns |
| --- | --- | --- |
| `pubchem50k` | `data/raw/pubchem_50k.csv` | `smiles` |
| `bbbp` | `data/raw/bbbp.csv` | `smiles`, `p_np` |
| `lightbbb` | `data/raw/LightBBB.csv` | `smiles`, `BBclass` |
| `b3db` | `data/raw/B3DB_classification.csv` | `smiles`, `label` |

If a downloaded file uses a different filename or column name, update `configs/datasets.yaml` once. The same preparation and loading code is then reused by pretraining and all downstream pipelines. Generated CSV files store repository-relative image paths, and the loaders resolve those paths automatically so a generated dataset can be moved with the repository.

## Molecular image generation

Open `src/generate_dataset.py` and choose one or more datasets:

```python
DATASETS = ["pubchem50k"]

# Examples:
# DATASETS = ["bbbp"]
# DATASETS = ["bbbp", "lightbbb", "b3db"]
```

Then run the pipeline:

```bash
python src/generate_dataset.py
```

The same file can generate several datasets or override the data location:

```bash
python src/generate_dataset.py --datasets bbbp lightbbb b3db
python src/generate_dataset.py --datasets bbbp --raw-csv data/raw/bbbp.csv --image-root data/images --num-views 120
```

The default rendering procedure generates 120 views per molecule at 224 × 224 pixels using up to five conformers. The geometry-space augmentation uses independent rotations in `[-15°, 15°]` around each axis and atom masking sampled from `[0, 0.15]`. A fixed scaffold image is generated for the reconstruction target. Completed molecules are skipped when the script is restarted.

## Pretraining

The default pretraining settings are in `configs/pretrain.yaml`. Pretraining is independent of all BBBP labels and downstream metrics: the model is selected only when the total held-out pretraining loss decreases. Early stopping uses patience 10.

Open `src/pretrain.py` to select the dataset or training checkpoint:

```python
PRETRAIN_DATASET = "pubchem50k"
CHECKPOINT_PATH = None
```

Run:

```bash
python src/pretrain.py
```

Paths and common run settings can be overridden when needed:

```bash
python src/pretrain.py --dataset pubchem50k --processed-csv data/processed/pubchem_50k_processed.csv
python src/pretrain.py --checkpoint checkpoints/last_pretrain_checkpoint.pth --device cuda
```

The encoder is saved to `checkpoints/best_3bpgim.pth`. The most recent full training state is saved to `checkpoints/last_pretrain_checkpoint.pth`.

DCLW is the default pretraining loss. SimCLR, supervised contrastive loss, and supervised DCLW are also defined in `src/cgim/losses.py`. To use SimCLR, change the following value in `configs/pretrain.yaml`:

```yaml
training:
  contrastive_loss: simclr
```

## Fine-tuning

Open `src/finetune.py` and select a downstream dataset:

```python
DATASET = "bbbp"  # bbbp, lightbbb, or b3db
PRETRAINED_ENCODER_PATH = None
CHECKPOINT_PATH = None
```

With `PRETRAINED_ENCODER_PATH = None`, the pipeline reads the pretrained encoder path from the selected fine-tuning config. Run:

```bash
python src/finetune.py
```

For example, LightBBB can be selected without editing the file:

```bash
python src/finetune.py --dataset lightbbb --pretrained-encoder checkpoints/best_3bpgim.pth
```

The same pipeline is used for all three benchmarks. Dataset-specific label columns, fingerprint targets, duplicate handling, and scaffold splits are selected through `configs/datasets.yaml`; the BCE loss, optimizer, scheduler, early stopping, and checkpoint behavior remain shared.

## Evaluation

Open `src/evaluate.py` and select the dataset and checkpoint:

```python
DATASET = "bbbp"
CHECKPOINT_PATH = None
NUM_RUNS = 1
```

Run:

```bash
python src/evaluate.py
```

The evaluation reports ROC-AUC, PR-AUC, precision, recall, F1 score, accuracy, and Cohen's kappa for the training, validation, and test splits. With `CHECKPOINT_PATH = None`, the best checkpoint specified by the selected fine-tuning config is used.

Downstream loading standardizes parent fragments, functional groups, charges and tautomers with applicable stereochemistry retained. Full InChIKeys define duplicate groups, and entire within-source conflicting-label groups are removed before scaffold splitting. Inorganic parents remain eligible. The actual modeled splits and curation audit are saved under `outputs/<dataset>/curation`.

Pretraining retains empty scaffold cores with black targets and excludes missing, unreadable or black targets for nonempty cores before target fitting and splitting; the selected-row audit is saved under `outputs/<dataset>/pretrain_curation`. Rendering now exports the selected conformer explicitly. Existing images/checkpoints are unchanged; use a new image root and processed CSV to generate views with corrected conformer sampling.

Use `python src/finetune.py --dataset merged --splits-dir path/to/splits --processed-csv path/to/image_manifest.csv` for exact supplied partitions. The split directory contains `train.csv`, `validation.csv` (or `val.csv`), and `test.csv`, with `InChIKey,SMILES_standardized,label`. The image manifest joins on unique InChIKeys and supplies `image_path` and `image_smiles` identifying the rendered structure. Readable nonblack views with matching structures are required. The same option supports `bbbp`, `lightbbb`, and `b3db`. Feature PCA is fitted on training compounds.

Use `python src/curate.py --input raw.csv --source LightBBB --smiles-column smiles --label-column BBclass --output outputs/curated` to curate a source. Repeat the four source options to construct a merged dataset. Sources are curated independently, then shared identities with cross-source conflicting labels are excluded.

## Grad-CAM

`src/gradcam.py` applies the binary-logit Grad-CAM procedure to an individual molecular image. Select the image and fine-tuned checkpoint either in the settings block or with arguments:

```bash
python src/gradcam.py --dataset bbbp --image data/images/bbbp/molecule_127/img_0.png
```

The overlay is saved under `outputs/<dataset>/` in SVG and high-resolution PNG formats by default. The destination and formats can be changed with `--output-prefix` and `--plot-formats`.

Every pipeline lists its complete optional interface with `--help`, while running it without arguments keeps the defaults shown above.

## Citation

If you use this repository, please cite the associated article. The final publication information will be added after publication.

```bibtex
@article{mehrbaniyan2026bbbpCGIM,
  title   = {BBBP-CGIM: Blood-brain barrier permeability prediction via contrastive geometry image modeling},
  author  = {Mehrbaniyan, Abbas and Mansoori, Eghbal and Tahmasebi, Reza and Pishehvar, Armin},
  journal = {Soon},
  year    = {2026}
}
```
