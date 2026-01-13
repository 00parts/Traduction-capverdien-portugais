import os


import numpy as np
from inference import translate


encoder_input = np.load("../data/test/encoder_input.npy")

with open("../data/test/src.txt", encoding="utf-8") as f:
    src_lines = f.read().splitlines()

with open("../data/test/tgt.txt", encoding="utf-8") as f:
    tgt_lines = f.read().splitlines()

indices = [0, 3, 7, 15, 23, 42, 58, 73, 91, 105]

for i in indices:
    print("=" * 60)
    print("SRC :", src_lines[i])
    print("REF :", tgt_lines[i])
    print("HYP :", " ".join(translate(encoder_input[i:i+1], max_len=25))) 
