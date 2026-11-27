#  source Dutch_LVC_FVC_pairs/.env && pytest ${TEST_PATH}/util/test_misc.py -v
import os
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
from dotenv import load_dotenv
from collections import defaultdict
import unittest
from Dutch_LVC_FVC_pairs.code.util.misc import add_list_dicts

load_dotenv()

TEST_PATH = os.getenv("TEST_PATH")
IO_PATH = os.getenv("IO_PATH")


def test_add_list_dicts():
    d1 = defaultdict(list,{"a":[1,2],
                           "b":[5,6,7]})
    d2 = defaultdict(list,{"a":[40,50]})
    unittest.TestCase().assertDictEqual(add_list_dicts(d1,d2),
                                        defaultdict(list,{"a":[1,2,40,50],"b":[5,6,7]}))