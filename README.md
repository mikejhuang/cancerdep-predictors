# cancerdep-predictors
Determine predictors for cancer dependencies. 

## Requirements
1. CCLE mutations dataset (CCLE_mutation.csv)
2. CCLE gene expression dataset (CCLE_expression.csv)
3. CRISPR gene dependency dataset (CRISPR_gene_effect.csv)

Source: https://depmap.org/portal/download/

## Instructions
1. Set up parameters in params.json. To run more than one gene, add additional genes to list in `gene_names` parameter
2. Run `python analysis.py`
