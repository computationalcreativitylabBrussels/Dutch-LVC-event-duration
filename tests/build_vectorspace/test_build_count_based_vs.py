#  source Dutch_LVC_FVC_pairs/.env && pytest ${TEST_PATH}/build_vectorspace/test_build_count_based_vs.py -v
import os
import unittest


os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
import sys
from dotenv import load_dotenv
import pytest

from unittest.mock import patch
from pyspark.sql import SparkSession
from pyspark import SparkConf
from pyspark import SparkConf
from pyspark.testing.utils import assertDataFrameEqual

from pyspark.sql.types import *

from collections import defaultdict
import scipy.sparse as sp
import numpy as np


with patch.object(sys,'argv',["build_count_based_vs.py", "--input=<input>", "--freqs=<freqs>", "--output=<output>", "--basis-dim=8"]):
    from Dutch_LVC_FVC_pairs.code.build_vectorspace.build_count_based_vs import generate_basis_lemma_dict, process_sentence, DictAccumulatorParam, BASIS_DIM, StringAccumulatorParam, add_line_to_vector_space_file, convert_sparse_array_to_index_count_pairs, VECTOR_SPACE

load_dotenv()

TEST_PATH = os.getenv("TEST_PATH")
IO_PATH = os.getenv("IO_PATH")

def get_spark():
    spark = SparkSession.builder.master("local").appName("Search").config(conf=SparkConf()).getOrCreate()
    return spark


# Source - https://stackoverflow.com/a/45425803
# Posted by Chet
# Retrieved 2026-07-03, License - CC BY-SA 3.0




@pytest.fixture()
def spark_fixture():
    spark = get_spark()
    yield spark

def test_basis_lemma_dict(spark_fixture):
    test_data = [{"basis_idx": 0,"lemma_pos":"zo_ADV"},
                 {"basis_idx": 1,"lemma_pos":"gaan_VERB"},
                 {"basis_idx": 2,"lemma_pos":"dus_ADV"},
                 {"basis_idx": 3,"lemma_pos":"wel_ADV"},
                 {"basis_idx": 4,"lemma_pos":"nog_ADV"},]
    
    schema = StructType([StructField("basis_idx", IntegerType(), False),
                         StructField("lemma_pos", StringType(), False)])
    
    basis_df = spark_fixture.createDataFrame(test_data, schema)
    computed_df = generate_basis_lemma_dict(basis_df)

    correct = {"zo_ADV": 0, 
              "gaan_VERB": 1,
              "dus_ADV": 2,
              "wel_ADV": 3,
              "nog_ADV": 4}

    assert computed_df == correct

def test_process_sentence(spark_fixture):
    vectorspace = spark_fixture.sparkContext.accumulator(defaultdict(lambda: sp.csr_array((1,BASIS_DIM),dtype=np.int64)), DictAccumulatorParam())
    sentences = [["geacht_ADJ","mevrouw_SUBST","mijn_PRON","heer_SUBST","hoogwaardigheidsbekleder_SUBST","waarde_ADJ","collega_SUBST"],
                ["geacht_ADJ","mevrouw_SUBST"]]
    
    basis_lemma_dict = {"geacht_ADJ": 0,
                  "mevrouw_SUBST": 1,
                  "heer_SUBST": 2,
                  "hoogwaardigheidsbekleder_SUBST": 3,
                  "waarde_ADJ": 4,
                  "collega_SUBST": 5,
                  "dame_SUBST": 6,
                  "heer_SUBST": 7}
    
    target_words = ["geacht_ADJ",
                    "mevrouw_SUBST",
                    "mijn_PRON",
                    "heer_SUBST",
                    "hoogwaardigheidsbekleder_SUBST",
                    "waarde_ADJ",
                    "collega_SUBST",
                    "dame_SUBST",
                    "en_CONJ",
                    "heer_SUBST"]
    for sentence in sentences:
        process_sentence(vectorspace,sentence,target_words,basis_lemma_dict)

    result_dict = defaultdict(lambda: sp.lil_array((1,BASIS_DIM),dtype=np.int64))
    result_dict["geacht_ADJ"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    result_dict["geacht_ADJ"][0,basis_lemma_dict["heer_SUBST"]] += 1
    result_dict["geacht_ADJ"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    result_dict["geacht_ADJ"][0,basis_lemma_dict["waarde_ADJ"]] += 1

    result_dict["mevrouw_SUBST"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    result_dict["mevrouw_SUBST"][0,basis_lemma_dict["heer_SUBST"]] += 1
    result_dict["mevrouw_SUBST"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    result_dict["mevrouw_SUBST"][0,basis_lemma_dict["waarde_ADJ"]] += 1
    result_dict["mevrouw_SUBST"][0,basis_lemma_dict["collega_SUBST"]] += 1

    result_dict["mijn_PRON"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    result_dict["mijn_PRON"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    result_dict["mijn_PRON"][0,basis_lemma_dict["heer_SUBST"]] += 1
    result_dict["mijn_PRON"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    result_dict["mijn_PRON"][0,basis_lemma_dict["waarde_ADJ"]] += 1
    result_dict["mijn_PRON"][0,basis_lemma_dict["collega_SUBST"]] += 1

    result_dict["heer_SUBST"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    result_dict["heer_SUBST"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    result_dict["heer_SUBST"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    result_dict["heer_SUBST"][0,basis_lemma_dict["waarde_ADJ"]] += 1
    result_dict["heer_SUBST"][0,basis_lemma_dict["collega_SUBST"]] += 1

    result_dict["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    result_dict["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    result_dict["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["heer_SUBST"]] += 1
    result_dict["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["waarde_ADJ"]] += 1
    result_dict["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["collega_SUBST"]] += 1

    result_dict["waarde_ADJ"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    result_dict["waarde_ADJ"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    result_dict["waarde_ADJ"][0,basis_lemma_dict["heer_SUBST"]] += 1
    result_dict["waarde_ADJ"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    result_dict["waarde_ADJ"][0,basis_lemma_dict["collega_SUBST"]] += 1

    result_dict["collega_SUBST"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    result_dict["collega_SUBST"][0,basis_lemma_dict["heer_SUBST"]] += 1
    result_dict["collega_SUBST"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    result_dict["collega_SUBST"][0,basis_lemma_dict["waarde_ADJ"]] += 1

    result_dict["geacht_ADJ"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    result_dict["mevrouw_SUBST"][0,basis_lemma_dict["geacht_ADJ"]] += 1


    np.testing.assert_equal(vectorspace.value.keys(), result_dict.keys())

    for k,v in vectorspace.value.items():
        result_array = sp.csr_array(result_dict[k])

        # https://stackoverflow.com/a/77921982
        assert(np.all(v.indices == result_array.indices)
               and np.all(v.indptr == result_array.indptr)
               and np.all(v.data == result_array.data))

MY_VECTOR_SPACE = defaultdict(lambda: sp.lil_array((1,BASIS_DIM),dtype=np.int64))
@patch("Dutch_LVC_FVC_pairs.code.build_vectorspace.build_count_based_vs.VECTOR_SPACE", MY_VECTOR_SPACE)
def test_add_line_to_vector_space_file(spark_fixture):
    # https://stackoverflow.com/questions/34704684/restart-python-or-reload-modules-in-py-test-tests
    for key in list(sys.modules.keys()):
        if key.startswith("VECTOR_SPACE_OUTPUT") or key.startswith("add_line_to_vector_space_file"):
            del sys.modules[key]

    with patch.object(sys,'argv',["build_count_based_vs.py", "--input=<input>", "--freqs=<freqs>", "--output=<output>", "--basis-dim=8"]):
        from Dutch_LVC_FVC_pairs.code.build_vectorspace.build_count_based_vs import add_line_to_vector_space_file, VECTOR_SPACE 

    # sentence = ["geacht_ADJ","mevrouw_SUBST","mijn_PRON","heer_SUBST","hoogwaardigheidsbekleder_SUBST","waarde_ADJ","collega_SUBST"]

    basis_lemma_dict = {"geacht_ADJ": 0,
                "mevrouw_SUBST": 1,
                "heer_SUBST": 2,
                "hoogwaardigheidsbekleder_SUBST": 3,
                "waarde_ADJ": 4,
                "collega_SUBST": 5,
                "dame_SUBST": 6,
                "heer_SUBST": 7}

    target_words = [{"voc_index":0, "freq":5, "lemma_pos":"geacht_ADJ"},
                    {"voc_index":1, "freq":34, "lemma_pos":"mevrouw_SUBST"},
                    {"voc_index":2, "freq":849, "lemma_pos":"mijn_PRON"},
                    {"voc_index":3, "freq":25, "lemma_pos":"heer_SUBST"},
                    {"voc_index":4, "freq":357, "lemma_pos":"hoogwaardigheidsbekleder_SUBST"},
                    {"voc_index":5, "freq":327, "lemma_pos":"waarde_ADJ"},
                    {"voc_index":6, "freq":976, "lemma_pos":"collega_SUBST"},
                    {"voc_index":7, "freq":2963, "lemma_pos":"dame_SUBST"},
                    {"voc_index":8, "freq":256, "lemma_pos":"en_CONJ"},
                    {"voc_index":9, "freq":943, "lemma_pos":"heer_SUBST"}]

    target_words_schema = StructType([StructField('voc_index', IntegerType(), False),
                        StructField('lemma_pos', StringType(), False)])

    target_words_df = spark_fixture.createDataFrame(target_words, target_words_schema)

    VECTOR_SPACE["geacht_ADJ"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    VECTOR_SPACE["geacht_ADJ"][0,basis_lemma_dict["heer_SUBST"]] += 1
    VECTOR_SPACE["geacht_ADJ"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    VECTOR_SPACE["geacht_ADJ"][0,basis_lemma_dict["waarde_ADJ"]] += 1

    VECTOR_SPACE["mevrouw_SUBST"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    VECTOR_SPACE["mevrouw_SUBST"][0,basis_lemma_dict["heer_SUBST"]] += 1
    VECTOR_SPACE["mevrouw_SUBST"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    VECTOR_SPACE["mevrouw_SUBST"][0,basis_lemma_dict["waarde_ADJ"]] += 1
    VECTOR_SPACE["mevrouw_SUBST"][0,basis_lemma_dict["collega_SUBST"]] += 1

    VECTOR_SPACE["mijn_PRON"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    VECTOR_SPACE["mijn_PRON"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    VECTOR_SPACE["mijn_PRON"][0,basis_lemma_dict["heer_SUBST"]] += 1
    VECTOR_SPACE["mijn_PRON"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    VECTOR_SPACE["mijn_PRON"][0,basis_lemma_dict["waarde_ADJ"]] += 1
    VECTOR_SPACE["mijn_PRON"][0,basis_lemma_dict["collega_SUBST"]] += 1

    VECTOR_SPACE["heer_SUBST"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    VECTOR_SPACE["heer_SUBST"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    VECTOR_SPACE["heer_SUBST"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    VECTOR_SPACE["heer_SUBST"][0,basis_lemma_dict["waarde_ADJ"]] += 1
    VECTOR_SPACE["heer_SUBST"][0,basis_lemma_dict["collega_SUBST"]] += 1

    VECTOR_SPACE["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    VECTOR_SPACE["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    VECTOR_SPACE["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["heer_SUBST"]] += 1
    VECTOR_SPACE["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["waarde_ADJ"]] += 1
    VECTOR_SPACE["hoogwaardigheidsbekleder_SUBST"][0,basis_lemma_dict["collega_SUBST"]] += 1

    VECTOR_SPACE["waarde_ADJ"][0,basis_lemma_dict["geacht_ADJ"]] += 1
    VECTOR_SPACE["waarde_ADJ"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    VECTOR_SPACE["waarde_ADJ"][0,basis_lemma_dict["heer_SUBST"]] += 1
    VECTOR_SPACE["waarde_ADJ"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    VECTOR_SPACE["waarde_ADJ"][0,basis_lemma_dict["collega_SUBST"]] += 1

    VECTOR_SPACE["collega_SUBST"][0,basis_lemma_dict["mevrouw_SUBST"]] += 1
    VECTOR_SPACE["collega_SUBST"][0,basis_lemma_dict["heer_SUBST"]] += 1
    VECTOR_SPACE["collega_SUBST"][0,basis_lemma_dict["hoogwaardigheidsbekleder_SUBST"]] += 1
    VECTOR_SPACE["collega_SUBST"][0,basis_lemma_dict["waarde_ADJ"]] += 1

    VECTOR_SPACE_OUTPUT = spark_fixture.sparkContext.accumulator("", StringAccumulatorParam())

    

    for lemma in target_words_df.rdd.map(lambda r: (r[0],r[1])).sortByKey().map(lambda r: r[1]).collect():
        add_line_to_vector_space_file(lemma, VECTOR_SPACE_OUTPUT)

    VECTOR_SPACE_OUTPUT = VECTOR_SPACE_OUTPUT.value

    
    correct_output = "geacht_ADJ|[[1, 1], [3, 1], [4, 1], [7, 1]]\nmevrouw_SUBST|[[0, 1], [3, 1], [4, 1], [5, 1], [7, 1]]\nmijn_PRON|[[0, 1], [1, 1], [3, 1], [4, 1], [5, 1], [7, 1]]\nheer_SUBST|[[0, 1], [1, 1], [3, 1], [4, 1], [5, 1]]\nhoogwaardigheidsbekleder_SUBST|[[0, 1], [1, 1], [4, 1], [5, 1], [7, 1]]\nwaarde_ADJ|[[0, 1], [1, 1], [3, 1], [5, 1], [7, 1]]\ncollega_SUBST|[[1, 1], [3, 1], [4, 1], [7, 1]]\ndame_SUBST|[]\nen_CONJ|[]\nheer_SUBST|[[0, 1], [1, 1], [3, 1], [4, 1], [5, 1]]\n"

    assert  VECTOR_SPACE_OUTPUT  == correct_output


# @patch.object(sys, "argv", ["build_count_based_vs.py", f"--input={TEST_PATH}/test-data/cgn-2sen.tag.txt", f"--freqs={TEST_PATH}/preprocess/cgn-2sen_freqs.txt", f"--output={TEST_PATH}/build_vectorspace/test-cgn-2sen-vs", "--basis-dim=8", "--exclude-first=0","--freq-threshold=1", "--min-sentence-length=1"])
# def test_full_build_count_based_vs():
#     for key in list(sys.modules.keys()):
#             if key.startswith("Dutch_LVC_FVC_pairs") or key.startswith("test"):
#                 del sys.modules[key]

#     import Dutch_LVC_FVC_pairs.code.build_vectorspace.build_count_based_vs as bcbvs

    

    



