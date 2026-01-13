import numpy as np
import pickle
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input


MODEL_PATH = "../saved_models/seq2seq_basic.keras"
TOKENIZER_SRC = "../tokenizer_src.pkl"
TOKENIZER_TGT = "../tokenizer_tgt.pkl"



with open(TOKENIZER_SRC, "rb") as f:
    tokenizer_src = pickle.load(f)

with open(TOKENIZER_TGT, "rb") as f:
    tokenizer_tgt = pickle.load(f)

index_to_word_tgt = {v: k for k, v in tokenizer_tgt.word_index.items()}
index_to_word_tgt[0] = "<pad>"


model = load_model(MODEL_PATH)

#encoder
encoder_inputs = model.input[0]
encoder_emb = model.get_layer("encoder_embedding")(encoder_inputs)
encoder_lstm = model.get_layer("encoder_lstm")
_, state_h, state_c = encoder_lstm(encoder_emb)
encoder_model = Model(encoder_inputs, [state_h, state_c])

#decoder
decoder_inputs = model.input[1]
state_input_h = Input(shape=(state_h.shape[-1],))
state_input_c = Input(shape=(state_c.shape[-1],))

decoder_emb = model.get_layer("decoder_embedding")(decoder_inputs)
decoder_lstm = model.get_layer("decoder_lstm")
decoder_outputs, h, c = decoder_lstm(
    decoder_emb, initial_state=[state_input_h, state_input_c]
)
decoder_dense = model.get_layer("decoder_dense")
decoder_outputs = decoder_dense(decoder_outputs)

decoder_model = Model(
    [decoder_inputs, state_input_h, state_input_c],
    [decoder_outputs, h, c]
)

#traduction
def translate(input_seq, max_len=30):
    states = encoder_model.predict(input_seq, verbose=0)

    target_seq = np.array([[tokenizer_tgt.word_index["<sos>"]]])
    decoded_sentence = []

    for _ in range(max_len):
        output_tokens, h, c = decoder_model.predict(
            [target_seq] + states, verbose=0
        )

        sampled_token_index = int(np.argmax(output_tokens[0, -1, :]))
        sampled_word = index_to_word_tgt.get(sampled_token_index, "<unk>")

        if sampled_word == "<eos>":
            break

        decoded_sentence.append(sampled_word)

        target_seq = np.array([[sampled_token_index]])
        states = [h, c]

    return decoded_sentence
