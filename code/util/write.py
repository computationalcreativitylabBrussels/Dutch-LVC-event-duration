#! /usr/bin/env python

import os
from datetime import datetime
import json

'''
write_to_file write a string to a file, only if the path to the file does not exist
'''
def write_to_file(path,filename,string):
    os.makedirs(path,exist_ok=True)
    current_datetime = str(datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    output_path = os.path.join(path,f"{filename}_{current_datetime}.txt")
    with open(output_path, "x") as file:
        file.write(string)

def write_settings(path,filename,args):
    string = ""
    for e in args.items():
        string += "{} {}\n".format(e[0], e[1])
    write_to_file(path,filename,string)

def write_dictionary_to_json(path,filename,dict):
    os.makedirs(path,exist_ok=True)
    current_datetime = str(datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    output_path = os.path.join(path,f"{filename}_{current_datetime}.txt")
    with open(output_path, "x", encoding="utf-8") as file:
        file.write(json.dumps({filename: dict},indent=4, ensure_ascii=False))


'''
write_dict_to_csv writes a dictionary to a csv file with for each key-value pair one line (key,value\n) and fieldnames as header.
'''
def write_dict_to_csv(path,filename,dictionary,fieldnames,datetime=False):
    if not dictionary:
        raise ValueError(f"empty dictionary: {dictionary}")
    if (not fieldnames) or (not isinstance(fieldnames,list)) or len(fieldnames) != 2:
        raise ValueError(f"fieldnames should be a list of length 2, given {fieldnames}")
    
    os.makedirs(path,exist_ok=True)
    
    if datetime:
        current_datetime = str(datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        output_path = os.path.join(path,f"{filename}_{current_datetime}.txt")
    else:
        output_path = os.path.join(path,f"{filename}.txt")

    with open(output_path,"x",encoding="utf-8") as file:
        file.write(f"{','.join(fieldnames)}\n")
        for k,v in dictionary.items():
            file.write(f"{k},{v}\n")