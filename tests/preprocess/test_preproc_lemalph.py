from testbook import testbook

import os
from dotenv import load_dotenv

load_dotenv()

BASE_PATH = os.getenv("MPPATH")

@testbook("../../code/preprocess/preproc_lemalph.ipynb", execute=True)
def test_different_pos(testbook):
    func = testbook.get('convert_lemma_pos_freqs')
    input_path = os.path.join(BASE_PATH,"tests/test-data/lemalph-ZIJN.tsv")
    result = func(input_path)
    pos = set(result["zijn"].keys())
    required_values = {"N","SPEC","VNW","WW"}
    assert pos.symmetric_difference(required_values) == set()

@testbook("../../code/preprocess/preproc_lemalph.ipynb", execute=True)
def test_aggregated_counts(testbook):
    func = testbook.get('convert_lemma_pos_freqs')
    input_path = os.path.join(BASE_PATH,"tests/test-data/lemalph-ZIJN.tsv")
    result = func(input_path)
    counts = result["zijn"]
    required_values = {"N":[0,1,1], "SPEC":[6,2,8], "VNW":[11469,7591,19060], "WW":[180188,119703,299891]}
    assert counts == required_values

@testbook("../../code/preprocess/preproc_lemalph.ipynb", execute=True)
def test_lemma_accents(testbook):
    func = testbook.get('convert_lemma_pos_freqs')
    input_path = os.path.join(BASE_PATH,"tests/test-data/lemalph-accents-ZIJN.tsv")
    result = func(input_path)["cassière"]
    required_values = {"N":[5,0,5]}
    assert result == required_values

@testbook("../../code/preprocess/preproc_lemalph.ipynb", execute=True)
def test_lemma_capitalisation(testbook):
    func = testbook.get('convert_lemma_pos_freqs')
    input_path = os.path.join(BASE_PATH,"tests/test-data/lemalph-accents-ZIJN.tsv")
    result = func(input_path)
    assert result['Cast'] == {"N":[1, 9, 10],"SPEC":[0,1,1]}

    '''
    Cast N and cast N are aggregated into Cas N, because the written form of the 5-column is based on the phonetic transcription, so we use _Cast_ minus the underscore characters as the lemma of the entries.

    1      8      9    cast
    0      1      1    Cast
    0      1      1    _Cast_
                0      1      1    N(eigen,ev,basis,zijd,stan)     Cast
                1      8      9    N(soort,ev,basis,zijd,stan)     cast
                0      1      1    SPEC(deeleigen)                 Cast
              '''
    
@testbook("../../code/preprocess/preproc_lemalph.ipynb", execute=True)
def test_write_to_csv(testbook,tmp_path):
    aggreg = testbook.get('convert_lemma_pos_freqs')
    write_to_csv = testbook.get('write_to_csv')
    input_path = os.path.join(BASE_PATH,"tests/test-data/lemalph-ZIJN.tsv")
    result = aggreg(input_path)
    dir = tmp_path / "write-test"
    dir.mkdir()
    temp_file = dir / "ZIJN.tsv"
    write_to_csv(result,temp_file)

    zijn_counts = '''0	1	1	zijn	N
6	2	8	zijn	SPEC
11469	7591	19060	zijn	VNW
180188	119703	299891	zijn	WW'''

    with open(temp_file,"r") as f:
        written = f.read()

    assert written == zijn_counts