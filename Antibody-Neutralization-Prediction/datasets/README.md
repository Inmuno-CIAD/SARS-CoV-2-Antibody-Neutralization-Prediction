# Public antibody datasets

The three CSV files contain the training, validation and test partitions of the curated labeled antibody dataset.

## Dataset splits

| File | Records | Label 1 (neutralizing) | Label 0 (non-neutralizing) |
| --- | ---: | ---: | ---: |
| `sarscov2_train.csv` | 5,526 | 3,242 | 2,284 |
| `sarscov2_valid.csv` | 691 | 418 | 273 |
| `sarscov2_test.csv` | 690 | 409 | 281 |
| Total | 6,907 | 4,069 | 2,838 |

The `WT_label` column represents binary neutralization classification against ancestral SARS-CoV-2 (WT): 1 indicates a neutralizing antibody and 0 indicates a non-neutralizing antibody. Each record contains the heavy and light chain sequences, concatenated sequence representations and complementarity-determining regions (CDRs).

## Literature provenance

Each dataset contains a `Reference` column with the titles of the articles associated with the corresponding antibody. When multiple articles are associated with an antibody, their titles are separated by a vertical bar ( | ).

Article titles are available for 6,906 of the 6,907 antibodies. A blank value indicates that the article title was unavailable.

The `Reference` column contains bibliographic metadata and is not intended to be used as a model input or classification label.

## Data availability

The private CIAD antibody repertoire is not included in this directory.
