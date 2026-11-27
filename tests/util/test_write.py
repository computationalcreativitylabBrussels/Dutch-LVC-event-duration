import unittest
from tempfile import NamedTemporaryFile, TemporaryDirectory
import os
from collections import Counter
import logging

from Dutch_LVC_FVC_pairs.code.util.write import write_dict_to_csv

log = logging.getLogger(__name__)
log.setLevel(logging.DEBUG)

class TestWriteDictToCSV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = TemporaryDirectory()
        cls.temp_dir_name = cls.temp_dir.name
        cls.temp_output_file_path = os.path.join(cls.temp_dir_name,"dummy-name.txt")

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_empty_dict(self):
        with self.assertRaises(ValueError):
            write_dict_to_csv("ignore","dummy-name",{},["field-1","field-2"])

    def test_empty_fieldnames(self):
        with self.assertRaises(ValueError):
            write_dict_to_csv("ignore","dummy-name",{"some":"entry"},[])

    def test_nonlist_fieldnames(self):
            with self.assertRaises(ValueError):
                write_dict_to_csv("ignore","dummy-name",{"some":"entry"},1)

    def test_valid_dict(self):
        write_dict_to_csv(self.temp_dir_name,"dummy-name",{"some":"entry","another":"one"},["key","value"])
        desired_file_content = """key,value\nsome,entry\nanother,one\n"""
        with open(self.temp_output_file_path,"r") as file:
            content = file.read()
            self.assertEqual(content,desired_file_content)

    def test_counter_dict(self):
        fname = "dummy"
        write_dict_to_csv(self.temp_dir_name,fname,Counter({"some":4, "another": 1}),["key","value"])
        desired_file_content = """key,value\nsome,4\nanother,1\n"""
        with open(os.path.join(f"{self.temp_dir_name}/{fname}.txt"),"r") as file:
            content = file.read()
            self.assertEqual(content,desired_file_content)

if __name__ == "__main__":
    unittest.main(verbosity=2)

#  source Dutch_LVC_FVC_pairs/.env && python ${TEST_PATH}/util/test_write.py
#  source Dutch_LVC_FVC_pairs/.env && pytest ${TEST_PATH}/util/test_write.py