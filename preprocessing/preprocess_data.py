from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

import numpy as np
import pickle



def load_corpus(src_path, tgt_path):
    with open(src_path, encoding='utf-8') as f:
        src_lines = f.read().splitlines()
    with open(tgt_path, encoding='utf-8') as f:
        tgt_lines = f.read().splitlines()
    return src_lines[:100000], tgt_lines[:100000]

def clean(sentence):
    sentence = sentence.lower().strip()
    return sentence


src_sentences, tgt_sentences = load_corpus("../capverdien.txt", "../portugais.txt")

assert len(src_sentences) == len(tgt_sentences), \
    "Source et cible n'ont pas le même nombre de phrases"

src_sentences = [clean(s) for s in src_sentences]
tgt_sentences = [clean(s) for s in tgt_sentences]

tgt_sentences = [f"<sos> {s} <eos>" for s in tgt_sentences]

tokenizer_src = Tokenizer(num_words=30000, filters='', oov_token='<unk>')
tokenizer_tgt = Tokenizer(num_words=30000, filters='', oov_token='<unk>')

tokenizer_src.fit_on_texts(src_sentences)
tokenizer_tgt.fit_on_texts(tgt_sentences)

encoder_input_seq = tokenizer_src.texts_to_sequences(src_sentences)
decoder_seq = tokenizer_tgt.texts_to_sequences(tgt_sentences)

MAX_LEN_SRC = max(len(seq) for seq in encoder_input_seq)
MAX_LEN_TGT = max(len(seq) for seq in decoder_seq)

encoder_input_data = pad_sequences(
    encoder_input_seq,
    maxlen=MAX_LEN_SRC,
    padding='post'
)

decoder_input_data = pad_sequences(
    decoder_seq,
    maxlen=MAX_LEN_TGT,
    padding='post'
)

decoder_target_data = decoder_input_data[:, 1:]
decoder_input_data = decoder_input_data[:, :-1]


np.save('encoder_input.npy', encoder_input_data.astype("int32"))
np.save('decoder_input.npy', decoder_input_data.astype("int32"))
np.save('decoder_target.npy', decoder_target_data.astype("int32"))

with open('tokenizer_src.pkl', 'wb') as f:
    pickle.dump(tokenizer_src, f)
with open('tokenizer_tgt.pkl', 'wb') as f:
    pickle.dump(tokenizer_tgt, f)

vocab_size_src = min(30000, len(tokenizer_src.word_index) + 1)
vocab_size_tgt = min(30000, len(tokenizer_tgt.word_index) + 1)

print("Vocab source:", vocab_size_src)
print("Vocab cible:", vocab_size_tgt)

print(encoder_input_data.shape)
print(decoder_input_data.shape)
print(decoder_target_data.shape)

print(src_sentences[0])
print(encoder_input_seq[0])
print(encoder_input_data[0])
