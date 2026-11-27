#! /usr/bin/env python
""" Usage: validate_vector_space.py --vectorspace=<ppmi-vectorspace> --basis-dimension=<basis-dimension> --dataset=<dataset> --dataset-pos=<dataset-pos> --output=<output> [--word1-col=<word1-col> --word2-col=<word2-col> --pos-col=<pos-col> --humsim-col=<humsim-col>]
    
Compute Spearman's rho correlation between model similarity and human similarity judgements on word similarity tasks.
"""
from docopt import docopt
import os
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
from pyspark.sql import SparkSession
from typedspark import DataSet

import pandas as pd
import logging
import numpy as np
from numpy.linalg import norm
from scipy import stats
import re
import csv

from Dutch_LVC_FVC_pairs.code.util.read import read_ppmi_vector_space
from Dutch_LVC_FVC_pairs.code.util.misc import convert_to_sparse_vector
from Dutch_LVC_FVC_pairs.code.util.similarity import cosine_similarity
from Dutch_LVC_FVC_pairs.code.util.write import write_settings, write_to_file

from collections import defaultdict

BASIS_DIM = 2000


ARGS = docopt(__doc__)
VECTORSPACE_PATH = ARGS['--vectorspace']
BASIS_DIMENSION = int(ARGS['--basis-dimension'])
WORD1_COL = ARGS["--word1-col"]
WORD2_COL = ARGS["--word2-col"]
HUMSIM_COL = ARGS["--humsim-col"]
DATASET = ARGS['--dataset']
DATASET_POS = ARGS["--dataset-pos"]
POS_COL = ARGS["--pos-col"]
OUTPUT_PATH = ARGS['--output']
os.makedirs(OUTPUT_PATH,exist_ok=True)
DATASET_NAME = os.path.basename(DATASET).split(".")[0]


def convert_to_vector(basis_dim, basis_index_count):
        vector = [0] * basis_dim
        for basis_index, count in basis_index_count:
            vector[int(basis_index)] = count
        return vector



def calculate_cossim_humsim_corr(vector_space: DataSet, target_words_df):
    cossim = []
    eucldist = []
    dotprod = []
    manhat = []
    humsim = []
    not_found = []
    found_pairs = []

    for idx, row in target_words_df.iterrows():
        word1 = row[WORD1_COL]
        word2 = row[WORD2_COL]

        v1 = vector_space[word1]
        v2 = vector_space[word2]

        if v1 is None:
                not_found.append(word1)
        if v2 is None:
                not_found.append(word2)
        if v1 is not None and v2 is not None:
            v1 = np.array(v1.todense()[0],dtype=np.float64)
            v2 = np.array(v2.todense()[0],dtype=np.float64)
            found_pairs.append(f"{word1},{word2}")

            cosine_similarity_val = cosine_similarity(v1,v2)
            euclidean_distance = norm(v1-v2)
            dot_product = np.dot(v1,v2)
            manhattan = np.sum(np.abs(v1-v2))
            
            cossim.append(cosine_similarity_val)
            eucldist.append(euclidean_distance)
            dotprod.append(dot_product)
            manhat.append(manhattan)
            humsim.append(row[HUMSIM_COL])
        

    cossim_spearmans_rho = stats.spearmanr(np.array(cossim),np.array(humsim))
    eucldist_spearmans_rho = stats.spearmanr(np.array(eucldist),np.array(humsim))
    dotprod_spearmans_rho = stats.spearmanr(np.array(dotprod),np.array(humsim))
    manhattan_spearmans_rho = stats.spearmanr(np.array(manhat),np.array(humsim))

    not_found = list(set(not_found))
    words_not_found = len(not_found)
    pairs_processed = len(found_pairs)
    percent_processed = round(pairs_processed/target_words_df.shape[0]*100,2)

    results_summary = \
    "Cossim Spearman's Rho,Cossim p-value,Eucldist Spearman's Rho,Eucldist p-value,Dotprod Spearman's Rho,Dotprod p-value,#words not found,# pairs processed,% pairs processed\n"+ \
    "{};{};{};{};{};{};{};{};{}\n".format(cossim_spearmans_rho.statistic,cossim_spearmans_rho.pvalue,eucldist_spearmans_rho.statistic,eucldist_spearmans_rho.pvalue,dotprod_spearmans_rho.statistic,dotprod_spearmans_rho.pvalue,words_not_found,pairs_processed,percent_processed).replace(".",",")+ \
    "\nCosine Similarity Spearman's Rho: {}".format(cossim_spearmans_rho)+ \
    "\nEuclidean Distance Spearman's Rho: {}".format(eucldist_spearmans_rho)+ \
    "\nDot product Spearman's Rho: {}".format(dotprod_spearmans_rho)+ \
    "\nManhattan distance Spearman's Rho: {}".format(manhattan_spearmans_rho)+ \
    "\nNo word embedding found for {} words".format(words_not_found)+ \
    "\nProcessed word pairs {} pairs, {}%".format(pairs_processed, percent_processed)+ \
    "\nNo word embedding found for: {}".format(len(not_found))+ \
    "\nProcessed word pairs: {}".format(len(found_pairs))

    write_to_file(OUTPUT_PATH,f"summary_{DATASET_NAME}",results_summary)

    results_df = pd.DataFrame({
        "word1,word2": found_pairs,
        "humsim": humsim,
        "cossim": cossim,
        "eucldist": eucldist,
        "dotprod": dotprod,
        "manhat": manhat})
    
    np.savetxt(f"{OUTPUT_PATH}/values_{DATASET_NAME}.txt", results_df.values, fmt="%s", delimiter=",", header=",".join(results_df.columns), comments='')
    

def convert_to_pos_tag(tag):
    if tag in ["N","n","noun","NOUN","SUBST","NN"]:
        return "SUBST"
    elif tag in ["V","verb","VERB"]:
        return "VERB"
    elif tag in ["A","ADJ","adjective","adj"]:
        return "ADJ"
    elif tag in ["adverb","ADV","adv"]:
        return "ADV"
    else:
        raise ValueError(f"Tag {tag} not found")
    
def main():
    # https://stackoverflow.com/a/57008245
    logging.getLogger("py4j").setLevel(logging.INFO)

    write_settings(OUTPUT_PATH,f"validate_vs_{DATASET_NAME}_settings",ARGS)

    spark = SparkSession.builder \
        .config("spark.driver.memory", "10g")\
        .getOrCreate()

    ppmi_vector_space = read_ppmi_vector_space(spark,VECTORSPACE_PATH)
        

    data_pos_info = DATASET_POS
    if data_pos_info in ["NN","VB"]:
        # e.g., RG, MC, WS353
        pos = "SUBST" if data_pos_info == "NN" else "VERB"
        data = pd.read_csv(DATASET, sep=r'\t+', names=[WORD1_COL,WORD2_COL,HUMSIM_COL])
        # adapt dataframe to lemma_POS format identical to vector space entries
        data[[WORD1_COL,WORD2_COL]] = data[[WORD1_COL,WORD2_COL]].map(lambda w: f"{w.lower()}_{pos}")
    elif data_pos_info == "pos-idx-2":
        # e.g., SL999
        def to_lemma_pos(lemma,pos):
            #convert_to_pos_tag = lambda tag: "SUBST" if tag=="N" else ("ADJ" if tag=="A" else "VERB")
            pos = convert_to_pos_tag(pos)
            return f"{lemma.lower()}_{pos}"
        def convert_row_to_lemma_pos(word1,word2,pos):
            return [to_lemma_pos(word1,pos),to_lemma_pos(word2,pos)]
        
        data = pd.read_csv(DATASET, sep=r'\t+', header=0)[[WORD1_COL,WORD2_COL,POS_COL,HUMSIM_COL]]
        # adapt dataframe to lemma_POS format identical to vector space entries
        data = data.apply(lambda row: convert_row_to_lemma_pos(row[WORD1_COL], row[WORD2_COL], row[POS_COL]) + [row[HUMSIM_COL]], axis=1, result_type='expand')
        data.columns = [WORD1_COL,WORD2_COL,HUMSIM_COL]
    elif data_pos_info == "lemma-pos_lemma-pos":
        # e.g., MEN task
        def to_lemma_pos(old_lemma_pos):
            convert_to_pos_tag = lambda tag: "SUBST" if tag=="n" else ("ADJ" if tag=="j" else "VERB")
            lemma, pos = old_lemma_pos.split('-')
            pos = convert_to_pos_tag(pos)
            return f"{lemma.lower()}_{pos}"

        data = pd.read_csv(DATASET, sep=r'\s', names=[WORD1_COL,WORD2_COL,HUMSIM_COL])
        # adapt dataframe to lemma_POS format identical to vector space entries
        data[[WORD1_COL,WORD2_COL]] = data[[WORD1_COL,WORD2_COL]].map(lambda w: to_lemma_pos(w))

    # obtain all unique lemma_pos tokens
    unique_column_items = lambda df,column_name: set(df.get(column_name).to_list())
    tokens = unique_column_items(data,WORD1_COL).union(unique_column_items(data,WORD2_COL))

    ppmi_vector_space = ppmi_vector_space.where(ppmi_vector_space.lemma_pos.isin(tokens)).toPandas()

    ppmi_vector_space["ppmi"] = ppmi_vector_space["ppmi"].map(lambda index_counts : convert_to_sparse_vector(BASIS_DIM,index_counts))

    # convert to dictionary(lemma_POS,sparse ppmi vector)
    ppmi_vector_space = ppmi_vector_space.set_index("lemma_pos").to_dict()['ppmi']
    ppmi_vector_space = defaultdict(lambda: None, ppmi_vector_space)

    calculate_cossim_humsim_corr(ppmi_vector_space,data)
     

if __name__ == '__main__':
    main()


    
# source Dutch_LVC_FVC_pairs/.env && python Dutch_LVC_FVC_pairs/code/validate_vectorspace/validate_vector_space.py --vectorspace=${IO_PATH}/vector-space_min_freq_3/ppmi.txt --basis-dimension=2000 --output=${IO_PATH}/validation --dataset=${IO_PATH}/validation/data/SimLex-999-Dutch-final.txt --dataset-pos=pos-idx-2 --word1-col=word1 --word2-col=word2 --pos-col POS --humsim-col=SimLex999

# source Dutch_LVC_FVC_pairs/.env && python Dutch_LVC_FVC_pairs/code/validate_vectorspace/validate_vector_space.py --vectorspace=${IO_PATH}/vector-space_min_freq_3/ppmi.txt --basis-dimension=2000 --output=${IO_PATH}/validation --dataset=${IO_PATH}/validation/data/multisimlex.txt --dataset-pos=pos-idx-2 --word1-col=word1 --word2-col=word2 --pos-col=PoS --humsim-col=Multi-SimLex
        
