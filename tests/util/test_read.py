#  source Dutch_LVC_FVC_pairs/.env && pytest ${TEST_PATH}/util/test_read.py -v
import os
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
from dotenv import load_dotenv
import pytest
from pyspark.sql import SparkSession
from pyspark import SparkConf
from pyspark.testing.utils import assertDataFrameEqual
from pyspark.sql.types import *

import Dutch_LVC_FVC_pairs.code.util.read as my_read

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
    
def test_read_freqs_3_col(spark_fixture):
    test_data = [{"row_idx":0, "freq":89341, "lemma_pos":"zijn_VERB"},
                 {"row_idx":1, "freq":78769, "lemma_pos":"__SPEC"},
                 {"row_idx":2, "freq":75869, "lemma_pos":"de_ART"},
                 {"row_idx":3, "freq":64932, "lemma_pos":"en_CONJ"},
                 {"row_idx":4, "freq":1, "lemma_pos":"Tessel_SUBST"},
                 {"row_idx":5, "freq":1, "lemma_pos":"vermannen_VERB"},
                 {"row_idx":6, "freq":1, "lemma_pos":"verpleeghuis_SUBST"}]
    
    schema = StructType([StructField("row_idx", IntegerType(), False),
                          StructField('freq', IntegerType(), False),
                          StructField("lemma_pos", StringType(), False)])
    
    test_df = spark_fixture.createDataFrame(test_data, schema)
    path = os.path.join(TEST_PATH,"test-data/test_freqs.tsv")
    read_df = my_read.read_freqs(spark_fixture,path,delimiter_char="\t")
    assertDataFrameEqual(read_df,test_df)

def test_read_basis(spark_fixture):
    test_data = [{"basis_idx": 0,"lemma_pos":"zo_ADV"},
                 {"basis_idx": 1,"lemma_pos":"gaan_VERB"},
                 {"basis_idx": 2,"lemma_pos":"dus_ADV"},
                 {"basis_idx": 3,"lemma_pos":"wel_ADV"},
                 {"basis_idx": 4,"lemma_pos":"nog_ADV"},]
    
    schema = StructType([StructField("basis_idx", IntegerType(), False),
                         StructField("lemma_pos", StringType(), False)])
    
    test_df = spark_fixture.createDataFrame(test_data, schema)
    freqs_path = os.path.join(IO_PATH,"preprocess/lemma_pos_freqs.tsv")
    freqs = my_read.read_freqs(spark_fixture,freqs_path,delimiter_char="\t")

    read_df = my_read.read_basis(freqs,5,5)
    assertDataFrameEqual(read_df,test_df)


def test_read_corpus(spark_fixture):  
    test_df = spark_fixture.createDataFrame([Row(value="geacht_ADJ mevrouw_SUBST mijn_PRON heer_SUBST hoogwaardigheidsbekleder_SUBST waarde_ADJ collega_SUBST dame_SUBST en_CONJ heer_SUBST "),
                                             Row(value="door_PREP sommig_PRON worden_VERB stellen_VERB dat_CONJ de_ART Antwerps_ADJ universiteit_SUBST een_ART provincialistisch_ADJ karakter_SUBST hebben_VERB en_CONJ onvoldoend_ADJ zullen_VERB inspelen_VERB op_PREP of_CONJ rekening_SUBST houden_VERB met_PREP de_ART nieuw_ADJ ontwikkeling_SUBST ")])
    input_path = os.path.join(TEST_PATH,"test-data/cgn-2sen.tag.txt")
    read_df = my_read.read_corpus(spark_fixture,input_path)

    assertDataFrameEqual(read_df,test_df)

def test_read_target_words(spark_fixture):
    test_data = [{"row_idx":0, "freq":1, "lemma_pos":"zijn_VERB"},
                 {"row_idx":1, "freq":2, "lemma_pos":"__SPEC"},
                 {"row_idx":2, "freq":5, "lemma_pos":"de_ART"},
                 {"row_idx":3, "freq":5, "lemma_pos":"en_CONJ"},
                 {"row_idx":4, "freq":13, "lemma_pos":"Tessel_SUBST"},
                 {"row_idx":5, "freq":14, "lemma_pos":"vermannen_VERB"},
                 {"row_idx":6, "freq":25, "lemma_pos":"verpleeghuis_SUBST"}]
    
    test_schema = StructType([StructField("row_idx", IntegerType(), False),
                          StructField('freq', IntegerType(), False),
                          StructField("lemma_pos", StringType(), False)])
    
        
    target_words_schema = StructType([StructField('voc_index', IntegerType(), False),
                         StructField('lemma_pos', StringType(), False)])
    
    test_df = spark_fixture.createDataFrame(test_data, test_schema)
    read_df = my_read.read_target_words(test_df,5,5)


    result_data = [{"voc_index":0, "freq":5, "lemma_pos":"de_ART"},
                 {"voc_index":1, "freq":5, "lemma_pos":"en_CONJ"},
                 {"voc_index":2, "freq":13, "lemma_pos":"Tessel_SUBST"},
                 {"voc_index":3, "freq":14, "lemma_pos":"vermannen_VERB"},
                 {"voc_index":4, "freq":25, "lemma_pos":"verpleeghuis_SUBST"}]

    
    result_df = spark_fixture.createDataFrame(result_data, target_words_schema)

    assertDataFrameEqual(read_df,result_df)
