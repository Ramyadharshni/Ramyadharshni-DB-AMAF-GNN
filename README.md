# DB-AMAF-GNN

Dual-branch GNN with structure and attribute multi-hop encoders (global key/query
attention), parallel GCN streams and per-layer learnable fusion gates, for node
classification on homophilous and heterophilous graphs.

## Installation
```bash
pip install -r requirements.txt
```

## Datasets
Cora, Citeseer, Pubmed, Texas, Cornell, Actor, Squirrel, Chameleon. They are
downloaded automatically through PyTorch Geometric on the first run.

## Usage
```bash
python dbamaf_gnn.py                              # all 8 datasets, 20/60/20 split
python dbamaf_gnn.py --datasets Texas Cornell     # a subset
python dbamaf_gnn.py --splits 20,60 40,40 60,20   # several train,val splits (test = remainder)
python dbamaf_gnn.py --random 50                  # random search (50 configs) over the search space
python dbamaf_gnn.py --grid                       # full grid search (1728 configs per dataset)
```

## Protocol
- Random train/val/test splits, 10 fixed seeds per dataset (`DATASET_SEEDS` in `dbamaf_gnn.py`)
- Test accuracy and macro-F1 are taken at the epoch with the best validation accuracy
- Reported as mean +/- 95% confidence interval (t-distribution)
- With `--grid`, the configuration is chosen by validation accuracy, never test accuracy
- Per-dataset hyperparameters (hops, kNN k, hidden size, learning rate, dropout, weight decay) are set in `DATASET_CFG`

## Search space
learning rate {0.01, 0.03, 0.05, 0.07}; dropout {0.3, 0.5, 0.7}; weight decay {5e-6, 5e-4, 5e-3};
hidden dimension {32, 64, 128}; kNN k {3, 5, 7, 9}; hops P {0, 1, 2, 3}.
Configurations are ranked by mean validation accuracy over `--search_seeds` seeds; the selected
configuration is then evaluated with all 10 seeds.

## Results
Results are written to `results.csv` after every dataset.

## Citation
Add your paper's BibTeX here.
