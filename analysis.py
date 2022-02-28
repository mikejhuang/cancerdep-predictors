from utils import *
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

class CancerDepAnalysis:
    
    def __init__(self,
                 mutations_df: pd.DataFrame,
                 gene_expr_df: pd.DataFrame,
                 depsores_df: pd.DataFrame):
        
        self.mutations_df = mutations_df
        self.gene_expr_df = gene_expr_df
        self.depscores_df = depscores_df
        
    
    
    def generate_features(self):
        
        # Get intersection of datasets for genes and cell lines
        self.genes_intersect_ = genes_intersect(self.depscores_df,
                                                self.gene_expr_df,
                                                self.mutations_df)
        
        self.ccles_intersect_ = ccles_intersect(self.depscores_df,
                                                self.gene_expr_df,
                                                self.mutations_df)
        
        # Assign index to gene and ccle values with hash functions
        self.genehash_ = genehash(self.genes_intersect_)
        self.cclehash_ = cclehash(self.ccles_intersect_)
        
        # Subset mutations data with intersection of genes and cell lines
        mutations_df_subset = format_mutations_df(self.mutations_df,
                                                  self.genehash_,
                                                  self.cclehash_)
        
        # Get index for genes and cell lines for each row in mutations_df_subset
        geneidxs = [self.genehash_[gene] for gene in mutations_df_subset.Hugo_Symbol.values]
        ccleidxs = [self.cclehash_[ccle] for ccle in mutations_df_subset.DepMap_ID.values]
        deleterious_vals = mutations_df_subset.isDeleterious.values
        
        # Subset gene expression data with intersection of genes and cell lines
        # Log transform and normalize to modified z-score x' = (x-median)/std
        gene_expr_df_subset = format_gene_expr_df(self.gene_expr_df,
                                                  self.genes_intersect_,
                                                  self.genehash_,
                                                  self.ccles_intersect_)
        
        # Create features matrix for model input
        self.num_ccles = self.ccles_intersect_.shape[0]
        self.num_genes = self.genes_intersect_.shape[0]
        self.X = np.zeros((self.num_ccles, self.num_genes, 2))

        for i in range(len(geneidxs)):
            self.X[ccleidxs[i], geneidxs[i], 0] = deleterious_vals[i]

        for i in range(self.num_ccles):
            self.X[i, :, 1] = gene_expr_df_subset.iloc[i]

        self.X = np.concatenate([self.X[:,:,0], self.X[:,:,1]], axis=1)
        return self.X
    
    def generate_labels(self,
                        gene_name: str,
                        ):
        mask = np.array([gene.find(gene_name) for gene in self.depscores_df.columns.values])
        mask = mask != -1
        y_df = self.depscores_df.loc[self.ccles_intersect_].iloc[:,mask]
        self.y = y_df.iloc[:,0].values
        return self.y 

if __name__ == "__main__":
    
    # load parameters
    with open("parameters.json") as f:
        params = json.load(f)
    
    print("loading data")
    mutations_df = pd.read_csv(params["mutations_path"])
    gene_expr_df = pd.read_csv(params["gene_expr_path"], index_col=[0])
    depscores_df = pd.read_csv(params["depscores_path"], index_col=[0])
    
    print("generating features and labels")
    analysis = CancerDepAnalysis(mutations_df, gene_expr_df, depscores_df)
    X = analysis.generate_features()
    
    for gene_name in eval(params["gene_names"]):
        y = analysis.generate_labels(gene_name)
        
        print("fitting data to random forest regressor model")
        regr = RandomForestRegressor(max_depth=2, random_state=0, n_jobs=-1, verbose=True, oob_score=True)
        regr.fit(X, y)
        
        # Get sorted feature importance scores
        feat_impt_argsort = regr.feature_importances_.argsort()[::-1]
        feat_impt = regr.feature_importances_[feat_impt_argsort]
        genes_mut = [gene+'_mut' for gene in analysis.genes_intersect_]
        genes_expr = [gene+'_expr' for gene in analysis.genes_intersect_]
        feature_names = np.concatenate([genes_mut,genes_expr])
        feat_impt_names = feature_names[feat_impt_argsort]
        gene_names = [gene.split("_")[0] for gene in feat_impt_names]
        feat_importance_df = pd.DataFrame({"feature importance":feat_impt}, index=gene_names).iloc[:50]
        feat_importance_df.to_csv(f"feature_importance_{gene_name}.csv")
        print(feat_importance_df)
        
        # Generate cell-gene matrix with top important features
        dep_mask = y < -0.5
        X_dep = X[dep_mask]
        X_dep = X_dep[:,feat_impt_argsort]
        
        # PCA 
        pca = PCA(n_components=2)
        embedding = pca.fit_transform(X_dep[:,:params["num_top_features"]])
        
        # Generate clusters with kmeans
        kmeans = KMeans(n_clusters=params["k_means_clusters"], random_state=0).fit(embedding)
        labels = kmeans.labels_
        
        # Plot
        plt.style.use("seaborn")
        for label in set(labels):
            plt.scatter(embedding[labels==label,0], embedding[labels==label,1], label=label)
        plt.title(f"{gene_name} dependent cell-lines, PCA of top 50 features")
        plt.xlabel("PCA-1")
        plt.ylabel("PCA-2")
        plt.legend()
        plt.savefig(f"PCA_clusters_{gene_name}.png")
        plt.close()