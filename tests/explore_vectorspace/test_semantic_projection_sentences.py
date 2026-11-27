import unittest
from scipy.sparse import lil_array
import os
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
import pandas as pd
import numpy as np

from Dutch_LVC_FVC_pairs.code.explore_vectorspace.semantic_projection_sentences import compose_sentence_vector

def test_compose_sentence_vector():
    dummy_sentence = "maar_CONJ  dat_PRON zijn_VERB veel_PRON ding_SUBST"
    dummy_vector_space = pd.DataFrame({
        "lemma_pos": ["maar_CONJ",  "dat_PRON", "zijn_VERB", "veel_PRON", "ding_SUBST"],
        "ppmi_sparse": [lil_array([[0,0,0,0,1]]),
                        lil_array([[0,0,0,1,0]]),
                        lil_array([[0,0,1,0,0]]),
                        lil_array([[0,1,0,0,0]]),
                        lil_array([[1,0,0,0,0]])]
    })

    composed = compose_sentence_vector(dummy_sentence,dummy_vector_space,5)
    np.testing.assert_array_equal(composed.toarray(),np.array([[1,1,1,1,1]]))

    should_not_compose = compose_sentence_vector(dummy_sentence + " not_in_voc",dummy_vector_space,5)
    assert should_not_compose == None


#  source Dutch_LVC_FVC_pairs/.env && pytest ${TEST_PATH}/explore_vectorspace/test_semantic_projection_sentences.py -vvl