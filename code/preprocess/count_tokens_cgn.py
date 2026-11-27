#! /usr/bin/env python
""" Usage: count_tokens_cgn.py --cgn-path=<cgn-path> --output-path=<output-path>
   
Count the tokens in the preprocessed CGN to see if the amount of tokens makes sense in comparison to the total number of tokens in CGN (3.285.631 VL tokens).
The output is 2.263.472 tokens
"""
from docopt import docopt

import os, glob
import multiprocessing as mp
from collections import defaultdict


args = docopt(__doc__)
CORPUS_PATH = args['--cgn-path']
OUTPUT_PATH = args['--output-path']


if __name__ == "__main__":
    files =  [f for f in glob.glob(os.path.join(CORPUS_PATH, '*.tag.txt'))]

    count = 0
    lemma_pos = defaultdict(int)
    for p in files:
        with open(p,'r') as f:
            for l in f.readlines():
                count += len(l)
                for t in l.strip("\s\n").split():
                    lemma_pos[t] += 1
    print(f"total amount of tokens: {count}")

    sorted_lemmas = dict(sorted(lemma_pos.items(), key=lambda item: item[1], reverse=True))

    output_string = "\n".join(f"{i}\t{v}\t{k}" for i, (k, v) in enumerate(sorted_lemmas.items()))

    with open(OUTPUT_PATH, "w") as f:
        f.writelines(output_string)

    # source Dutch_LVC_FVC_pairs/.env && python Dutch_LVC_FVC_pairs/code/preprocess/count_tokens_cgn.py --cgn-path=${IO_PATH}/preprocess/preprocessed-cgn --output-path=${IO_PATH}/preprocess/lemma_pos_freqs.tsv


  