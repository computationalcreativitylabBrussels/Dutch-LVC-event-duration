import os
def write_dict_results(res_dict,path):
   os.makedirs(path,exist_ok=True)
   for c,sentences in res_dict.items():
        filename = '--'.join(c) if type(c) is tuple else c
        output_path = os.path.join(path,f"{filename}.txt")
        with open(output_path,"w",encoding="utf-8") as output_file:
            output_file.writelines("\n".join(list(set(map(lambda s: " ".join(s), sentences)))))