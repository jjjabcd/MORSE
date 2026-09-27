# Router data

## Source

The Router datasets in this directory were obtained from the
[RePO data repository](https://github.com/tmlr-group/RePO/tree/main/data). The files are redistributed here to make MORSE training and evaluation directly reproducible. Please also consult the upstream repository for its original documentation, license, and usage conditions.

## Layout

`TRAIN_multi_prop/` contains the BDP, BDQ, and BPQ Router training records.
`TEST_multi_prop/` contains separate seen-instruction and unseen-instruction test records.
JSON is the canonical format consumed by the code; CSV files are included for inspection.

Each JSON record contains a source SMILES, three optimization objectives, and an instruction
template.

| Task | Objectives | Train | Seen test | Unseen test |
|---|---|---:|---:|---:|
| BDP | BBBP, DRD2, penalized logP | 1,500 | 500 | 500 |
| BDQ | BBBP, DRD2, QED | 1,500 | 500 | 500 |
| BPQ | BBBP, penalized logP, QED | 1,500 | 500 | 500 |
