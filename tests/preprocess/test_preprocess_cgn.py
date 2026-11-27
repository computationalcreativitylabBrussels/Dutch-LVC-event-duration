from ast import arg
import os, sys
from dotenv import load_dotenv

from unittest.mock import patch
import unittest

load_dotenv()

BASE_PATH = os.getenv("MPPATH")
CGN_PATH = os.getenv("CGN_PATH")
TEST_PATH = os.getenv("TEST_PATH")

from lxml import etree

from docopt import docopt

p = os.path.join(BASE_PATH,"tests/test-data/cgn-one-sentence.xml")







SENTENCE_LABEL = 'pau'

args = ["preprocess_cgn.py", "--cgn-path="+p, "--output-path=ignore", "--pos-tags=True", "--punctuation=False"]
def test_process_sentence_pos_no_punct():
    with patch.object(sys,'argv',args):
        import Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn as preproc_cgn
        
        tree = etree.parse(p)

        correct_output = 'bewijs_SUBST of_CONJ geen_PRON bewijs_SUBST de_ART Amerikaans_ADJ moslim_SUBST hebben_VERB het_PRON sinds_PREP vorig_ADJ week_SUBST hard_ADJ te_PREP verduren_VERB \n'

        for e in tree.iter(SENTENCE_LABEL):
            assert preproc_cgn.process_sentence(e) == correct_output

args2 = ["preprocess_cgn.py", "--cgn-path="+p, "--output-path=ignore", "--pos-tags=True", "--punctuation=True"]
def test_process_sentence_pos_punct():
    # https://stackoverflow.com/questions/34704684/restart-python-or-reload-modules-in-py-test-tests
    for key in list(sys.modules.keys()):
        if key.startswith("Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn") or key.startswith("test"):
            del sys.modules[key]

    with patch.object(sys,'argv',args2):
        import Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn as preproc_cgn
    
        tree = etree.parse(p)

        correct_output = 'bewijs_SUBST of_CONJ geen_PRON bewijs_SUBST de_ART Amerikaans_ADJ moslim_SUBST hebben_VERB het_PRON sinds_PREP vorig_ADJ week_SUBST hard_ADJ te_PREP verduren_VERB ._PUNC \n'

        for e in tree.iter(SENTENCE_LABEL):
            assert preproc_cgn.process_sentence(e) == correct_output

args3 = ["preprocess_cgn.py", "--cgn-path="+p, "--output-path=ignore", "--pos-tags=True", "--punctuation=False","--articles=False"]
def test_process_sentence_pos_no_punct_no_art():
    # https://stackoverflow.com/questions/34704684/restart-python-or-reload-modules-in-py-test-tests
    for key in list(sys.modules.keys()):
        if key.startswith("Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn") or key.startswith("test"):
            del sys.modules[key]

    with patch.object(sys,'argv',args3):
        import Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn as preproc_cgn
    
        tree = etree.parse(p)

        correct_output = 'bewijs_SUBST of_CONJ geen_PRON bewijs_SUBST Amerikaans_ADJ moslim_SUBST hebben_VERB het_PRON sinds_PREP vorig_ADJ week_SUBST hard_ADJ te_PREP verduren_VERB \n'

        for e in tree.iter(SENTENCE_LABEL):
            assert preproc_cgn.process_sentence(e) == correct_output


p4 = os.path.join(BASE_PATH,"tests/test-data/cgn-1sen-interj.xml")
args4 = ["preprocess_cgn.py", "--cgn-path="+p4, "--output-path=ignore", "--pos-tags=True", "--punctuation=False","--articles=False","--interjections=False"]
def test_process_sentence_pos_no_punct_no_art_no_intj():
    # https://stackoverflow.com/questions/34704684/restart-python-or-reload-modules-in-py-test-tests
    for key in list(sys.modules.keys()):
        if key.startswith("Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn") or key.startswith("test"):
            del sys.modules[key]

    with patch.object(sys,'argv',args4):
        import Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn as preproc_cgn
    
        tree = etree.parse(p4)

        correct_output = 'in_PREP ieder_PRON geval_SUBST het_PRON kloppen_VERB niet_ADV veel_PRON \n'

        for e in tree.iter(SENTENCE_LABEL):
            assert preproc_cgn.process_sentence(e) == correct_output

p5 = os.path.join(BASE_PATH,"tests/test-data/cgn-1sen-interj.xml")
args5 = ["preprocess_cgn.py", "--cgn-path="+p5, "--output-path=ignore", "--pos-tags=True", "--punctuation=False","--articles=False","--interjections=False", "--lemmatise=False"]
def test_process_sentence_pos_no_punct_no_art_no_intj_no_lem():
    # https://stackoverflow.com/questions/34704684/restart-python-or-reload-modules-in-py-test-tests
    for key in list(sys.modules.keys()):
        if key.startswith("Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn") or key.startswith("test"):
            del sys.modules[key]

    with patch.object(sys,'argv',args5):
        import Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn as preproc_cgn
    
        tree = etree.parse(p5)

        correct_output = 'in_PREP ieder_PRON geval_SUBST het_PRON klopt_VERB niet_ADV meer_PRON \n'

        for e in tree.iter(SENTENCE_LABEL):
            assert preproc_cgn.process_sentence(e) == correct_output

p6 = os.path.join(BASE_PATH,"tests/test-data/cgn-2sen.tag.gz")
out6 = TEST_PATH+"/preprocess/preprocessed-cgn"
args6 = ["preprocess_cgn.py", "--cgn-path="+p6, "--output-path="+out6, "--pos-tags=True", "--punctuation=False","--interjections=False"]
def test_process_files(tmp_path):
    # https://stackoverflow.com/questions/34704684/restart-python-or-reload-modules-in-py-test-tests
    for key in list(sys.modules.keys()):
        if key.startswith("Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn") or key.startswith("test"):
            del sys.modules[key]
            
    with patch.object(sys,'argv',args6):
        import Dutch_LVC_FVC_pairs.code.preprocess.preprocess_cgn as preproc_cgn

        correct_output = '''geacht_ADJ mevrouw_SUBST mijn_PRON heer_SUBST hoogwaardigheidsbekleder_SUBST waarde_ADJ collega_SUBST dame_SUBST en_CONJ heer_SUBST 
door_PREP sommig_PRON worden_VERB stellen_VERB dat_CONJ de_ART Antwerps_ADJ universiteit_SUBST een_ART provincialistisch_ADJ karakter_SUBST hebben_VERB en_CONJ onvoldoend_ADJ zullen_VERB inspelen_VERB op_PREP of_CONJ rekening_SUBST houden_VERB met_PREP de_ART nieuw_ADJ ontwikkeling_SUBST 
'''
        preproc_cgn.process_file(p6)

        with open(out6+'/cgn-2sen.tag.txt','r') as f:
        
             assert f.read() == correct_output