#  source Dutch_LVC_FVC_pairs/.env && pytest ${TEST_PATH}/util/test_similarity.py -v

# source Dutch_LVC_FVC_pairs/.env && python ${TEST_PATH}/util/test_similarity.py
import unittest
from Dutch_LVC_FVC_pairs.code.util.similarity import cosine_similarity
import math


class TestCosineSimilarity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.basis_dim = 2000
        cls.v1 = [1.0] + [0.0] * 1999
        cls.v2 = [0.0, 1.0] + [0.0] * 1998
        cls.v3 = [0.5,math.sqrt(3) / 2]+[0]* (cls.basis_dim - 2)
        cls.v4 = [1]+[0]* (cls.basis_dim - 1)
        cls.v5 = [-1.0] + [0.0] * 1999
        cls.pms = [(cls.v1,cls.v2,0,0),
                   (cls.v2,cls.v2,0,1),
                   (cls.v3,cls.v4,1,0.5),
                   (cls.v1,cls.v5,0,-1)]

    def test_cosine_similarity(self):
        for v1,v2,dec,sim in self.pms:
            with self.subTest("Testing cosine similarities"):
                cossim = cosine_similarity(v1,v2)
                self.assertEqual(round(cossim,dec),sim)

if __name__ == "__main__":
    unittest.main(verbosity=2)