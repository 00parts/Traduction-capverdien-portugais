from translate.storage.tmx import tmxfile
import pandas as pd 

sentences_kea = []
sentences_pt = []


with open("./kea-pt.tmx", "rb") as file :
    tmx_file = tmxfile(file, "kea", "pt")
    
    for node in tmx_file.unit_iter():
        sentences_kea.append(node.source)
        sentences_pt.append(node.target)


with open("portugais.txt", "w") as f :
    for line in sentences_pt:
        f.write(line + "\n")

with open("capverdien.txt", "w") as f2 :
    for line in sentences_kea:
        f2.write(line + "\n")