import unittest
import os
from tempfile import NamedTemporaryFile, TemporaryDirectory
import logging
from collections import Counter

from Dutch_LVC_FVC_pairs.code.analysis.extracted_sentences_statistics import count_lines, count_all_lines

log = logging.getLogger(__name__)
log.setLevel(logging.DEBUG)

class TestCountLines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = TemporaryDirectory()
        cls.temp_dir_name = cls.temp_dir.name

        cls.temp_file_1 = NamedTemporaryFile(mode="w",newline="\n", dir=cls.temp_dir_name, suffix=".txt", delete=False) 
        cls.temp_file_1.write("line 1\n")
        cls.temp_file_1.close()

        cls.temp_file_2 = NamedTemporaryFile(mode="w",newline="\n", dir=cls.temp_dir_name, suffix=".txt", delete=False) 
        cls.temp_file_2.write("line 1\nline 2\nline3\n")
        cls.temp_file_2.close()

        cls.temp_file_paths = [cls.temp_file_1.name, cls.temp_file_2.name]

    def test_count_one_line(self):
        counted = count_lines(self.temp_file_paths[0])
        self.assertEqual(counted,1)

    def test_count_thre_line(self):
        counted = count_lines(self.temp_file_paths[1])
        self.assertEqual(counted,3)

    def test_count_all_lines(self):
        counted_dict = count_all_lines(self.temp_file_paths)
        keys = [os.path.basename(p).split(".")[0] for p in self.temp_file_paths]
        desired_result = Counter({keys[0]:1,keys[1]:3})
        self.assertDictEqual(counted_dict,desired_result)

if __name__ == "__main__":
    unittest.main(verbosity=2)

#  source Dutch_LVC_FVC_pairs/.env && python ${TEST_PATH}/analysis/test_extracted_sentences_statistics.py
#  source Dutch_LVC_FVC_pairs/.env && pytest ${TEST_PATH}/analysis/test_extracted_sentences_statistics.py