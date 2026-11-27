#! /usr/bin/env python
""" Usage: preprocess_cgn.py --cgn-path=<cgn-path> --output-path=<output-path> --pos-tags=<pos-tags> --punctuation=<punctuation> [--articles=<articles> --interjections=<interjections> --lemmatise=<lemmatise>]

Options:
--articles=<articles>               Boolean to in/exclude articles from the corpus. [default: True]
--interjections=<interjections>     Boolean to in/exclude interjections from the corpus. [default: True]
--lemmatise=<lemmatise>             Boolean indicating whether the output needs to be lemmatised. [default: True]
    
Preprocesses Corpus Gesproken Nederlands (input XML files with tagged transcriptions).
Produces files with one sentence per line of the form lemma_pos.
"""
from docopt import docopt

import os, glob
import multiprocessing as mp

from lxml import etree
from time import sleep
import gzip

from Dutch_LVC_FVC_pairs.code.util.write import write_settings


args = docopt(__doc__)
CORPUS_PATH = args['--cgn-path']
OUTPUT_PATH = args['--output-path']

os.makedirs(OUTPUT_PATH, exist_ok=True)

get_boolean = lambda arg: True if arg in ['True', 'true'] else False

POS_TAGS = get_boolean(args['--pos-tags'])
PUNCTUATION = get_boolean(args['--punctuation'])
ARTICLES = get_boolean(args["--articles"])
INTERJECTIONS = get_boolean(args["--interjections"])
LEMMATISE = get_boolean(args['--lemmatise'])

get_filename = lambda path: os.path.splitext(os.path.basename(path))[0]

SENTENCE_LABEL = 'pau'
POS_LABEL = 'pos'
LEMMA_LABEL = 'lem'
SURFACE_FORM_LABEL = "w"
TOKEN_LABEL = 'pw'
is_punctuation = lambda e:  e.tag == 'pl' and e.get('pos') == "LET()"

NL_pos_EN_pos = {
    "ADJ": "ADJ",
    "BW": "ADV",
    "LID": "ART",
    "N": "SUBST",
    "SPEC": "SPEC",
    "TSW": "INTERJ",
    "TW": "NUM",
    "VG": "CONJ",
    "VNW": "PRON",
    "VZ": "PREP",
    "WW": "VERB",
    "LET": "PUNC"
}

ADJ_tag = "ADJ"
ADV_tag = "BW"
ART_tag = "LID"
SUBST_tag = "N"
SPEC_tag = "SPEC"
INTERJ_tag = "TSW"
NUM_tag = "TW"
CONJ_tag = "VG"
PRON_tag = "VNW"
PREP_tag = "VZ"
VERB_tag = "WW"
PUNC_tag = "LET"



def process_sentence(s):
    result = []
    for e in s.iter():
        word_entry = ''
        if is_punctuation(e):
            if PUNCTUATION:
                word_entry += e.get(LEMMA_LABEL)
                if POS_TAGS:
                    word_entry += '_' + NL_pos_EN_pos[PUNC_tag]
                result.append(word_entry)
            else:
                continue
        elif e.tag == TOKEN_LABEL:
            pos = e.get(POS_LABEL).split('(')[0]
            if  (not ARTICLES and pos == ART_tag) or (not INTERJECTIONS and pos == INTERJ_tag):
                continue

            if LEMMATISE:
                word_entry += e.get(LEMMA_LABEL)
            else:
                word_entry += e.get(SURFACE_FORM_LABEL)
                

            if POS_TAGS:
                NL_pos = pos.split('(')[0]
                word_entry += '_' + NL_pos_EN_pos[NL_pos]
            result.append(word_entry)
    result += '\n'
    return ' '.join(result)

def process_file(file_path):
    with gzip.open(file_path,'r') as f:

        #https://stackoverflow.com/a/67995759
        parser = etree.XMLParser(dtd_validation=True)
        tree = etree.parse(f,parser)


        output_file_path = OUTPUT_PATH + '/' + get_filename(file_path) + '.txt'

        document = []
        for e in tree.iter(SENTENCE_LABEL):
            sentence = process_sentence(e)
            if sentence[0] != '\n':
                document.append(sentence)

    with open(output_file_path, 'w') as f:
        f.writelines(document)


def process_files():
    files =  [f for f in glob.glob(os.path.join(CORPUS_PATH, '*/*/*.gz'))]
    return process_file(files)

if __name__ == "__main__":
    output_parent_dir, output_filename = os.path.split(OUTPUT_PATH)
    write_settings(output_parent_dir+'/SETTINGS_'+output_filename,args)

    input_files = [f for f in glob.glob(os.path.join(CORPUS_PATH, '*/*/*.gz'))]

    with mp.Manager() as manager:
        with manager.Pool(processes=8) as pool:
            result = pool.map_async(process_file, iter(input_files))

            result.wait()

            pool.close()

            pool.join()
   

    # preprocess_cgn.py --cgn-path <cgn-path> --output-path <output-path> --pos-tags <pos-tags> --PUNCTUATION <PUNCTUATION>

    # source Dutch_LVC_FVC_pairs/.env && python Dutch_LVC_FVC_pairs/code/preprocess/preprocess_cgn.py --cgn-path=$CGN_PATH --output-path=${IO_PATH}/preprocess/preprocessed-cgn --pos-tags=True --punctuation=False --interjections=False


  