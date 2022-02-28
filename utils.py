import numpy as np
import pandas as pd

# Utils
def ccles_intersect(depscores_df,
                    gene_expr_df,
                    mutations_df):
        ccles_intersect_ = np.intersect1d(depscores_df.index.values, gene_expr_df.index.values)
        ccles_intersect_ = np.intersect1d(ccles_intersect_,  mutations_df.DepMap_ID.unique())
        return ccles_intersect_
        
def genes_intersect(depscores_df,
                    gene_expr_df,
                    mutations_df):
    genes_intersect_ = np.intersect1d(depscores_df.columns.values, gene_expr_df.columns.values)
    genes_intersect_ = [gene.split(" ")[0] for gene in genes_intersect_]
    genes_intersect_ = np.intersect1d(genes_intersect_, mutations_df.Hugo_Symbol.unique())
    return genes_intersect_

def cclehash(ccles_intersect_: np.array):
    cclehash_ = {ccle:ind for ind, ccle in enumerate(ccles_intersect_)}
    return cclehash_

def genehash(genes_intersect_: np.array):
    genehash_ = {gene:ind for ind, gene in enumerate(genes_intersect_)}
    return genehash_

# log transform with log values under threshold set to zero
def log_transform(array, threshold):
    log_array = []
    for n in array:
        if n < threshold:
            log_array.append(0)
        else:
            log_array.append(np.log10(n))
    return log_array

def normalize(array):
    array = np.array(array)
    zscore = array.std()
    if zscore != 0:
        return (array-np.percentile(array,50))/array.std()
    else:
        return (array-np.percentile(array,50))
    
def format_mutations_df(mutations_df: pd.DataFrame,
                        genehash: dict,
                        cclehash: dict,
                        ):
    gene_exists = [i for i, gene in enumerate(mutations_df.Hugo_Symbol.values) if genehash.get(gene) != None]
    df_filtered = mutations_df.iloc[gene_exists]
    ccle_exists = [i for i, ccle in enumerate(df_filtered.DepMap_ID.values) if cclehash.get(ccle) != None]
    df_filtered = df_filtered.iloc[ccle_exists]
    df_filtered = df_filtered.loc[np.array([~np.isnan(val) for val in df_filtered.isDeleterious])]
    return df_filtered

def format_gene_expr_df(gene_expr_df: pd.DataFrame,
                        genes_intersect_: np.array,
                        genehash_: dict,
                        ccles: np.array,
                        ):
    # From gene_expression data, select cell lines and genes found in all datasets
    df_subset = gene_expr_df.loc[ccles]
    # Get column indicies from genehash
    colnames = gene_expr_df.columns.values
    colnames = [gene.split(" ")[0] for gene in colnames]
    colinds_intersect = [i for i, gene in enumerate(colnames) if genehash_.get(gene) != None]
    df_subset = df_subset.iloc[:,colinds_intersect]
    colinds_intersect = [genehash_[gene] for gene in genes_intersect_]
    colnames = df_subset.columns.values
    colnames = [gene.split(" ")[0] for gene in colnames]
    gene_subset_hash = {gene:ind for ind, gene in enumerate(colnames)}
    colinds_intersect = [gene_subset_hash[gene] for gene in genes_intersect_]
    df_subset = df_subset.iloc[:,colinds_intersect]

    # log transform and normalize
    colnames = df_subset.columns.values
    for gene in colnames:
        df_subset[gene] = normalize(log_transform(df_subset[gene].values, 0.01))
    return df_subset