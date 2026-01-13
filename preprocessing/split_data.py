import numpy as np
from sklearn.model_selection import train_test_split
import os

ENCODER_INPUT_FILE = '../encoder_input.npy'
DECODER_INPUT_FILE = '../decoder_input.npy'
DECODER_TARGET_FILE = '../decoder_target.npy'

SRC_RAW_FILE = '../capverdien.txt'
TGT_RAW_FILE = '../portugais.txt'

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1 
TEST_RATIO = 0.1

SAVE_DIRS = ['train', 'val', 'test']

encoder_input = np.load(ENCODER_INPUT_FILE)
decoder_input = np.load(DECODER_INPUT_FILE)
decoder_target = np.load(DECODER_TARGET_FILE)

with open(SRC_RAW_FILE, encoding='utf-8') as f:
    src_lines = f.read().splitlines()

with open(TGT_RAW_FILE, encoding='utf-8') as f:
    tgt_lines = f.read().splitlines()

src_lines = src_lines[:100000]
tgt_lines = tgt_lines[:100000]

for d in SAVE_DIRS:
    if not os.path.exists(d):
        os.makedirs(d)

# --- Split test ---
(
    enc_train_val, enc_test,
    dec_train_val, dec_test,
    dec_tgt_train_val, dec_tgt_test,
    src_train_val, src_test,
    tgt_train_text, tgt_test_text
) = train_test_split(
    encoder_input,
    decoder_input,
    decoder_target,
    src_lines,
    tgt_lines,
    test_size=TEST_RATIO,
    random_state=42
)

# --- Split train / val ---
val_ratio_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)

(
    enc_train, enc_val,
    dec_train, dec_val,
    dec_tgt_train, dec_tgt_val,
    src_train, src_val,
    tgt_train_text, tgt_val_text
) = train_test_split(
    enc_train_val,
    dec_train_val,
    dec_tgt_train_val,
    src_train_val,
    tgt_train_text,
    test_size=val_ratio_adjusted,
    random_state=42
)

def save_split(name, enc, dec_in, dec_tar, src_text, tgt_text):
    np.save(f'{name}/encoder_input.npy', enc.astype("int32"))
    np.save(f'{name}/decoder_input.npy', dec_in.astype("int32"))
    np.save(f'{name}/decoder_target.npy', dec_tar.astype("int32"))

    with open(f'{name}/src.txt', 'w', encoding='utf-8') as f:
        for line in src_text:
            f.write(line + '\n')

    with open(f'{name}/tgt.txt', 'w', encoding='utf-8') as f:
        for line in tgt_text:
            f.write(line + '\n')

# --- Save ---
save_split('train', enc_train, dec_train, dec_tgt_train, src_train, tgt_train_text)
save_split('val', enc_val, dec_val, dec_tgt_val, src_val, tgt_val_text)
save_split('test', enc_test, dec_test, dec_tgt_test, src_test, tgt_test_text)

print("Split terminé !")
print(f"Train: {len(enc_train)}")
print(f"Val: {len(enc_val)}")
print(f"Test: {len(enc_test)}")