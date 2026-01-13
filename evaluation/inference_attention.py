import numpy as np
import pickle
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input, Dot, Activation, Concatenate


MODEL_PATH = "../saved_models/seq2seq_attention.keras"
TEST_DIR = "../data/test"

MAX_LEN = 50
HID_DIM = 512


encoder_input_test = np.load(f"{TEST_DIR}/encoder_input.npy")

with open(f"{TEST_DIR}/src.txt", encoding="utf-8") as f:
    src_texts = f.read().splitlines()

with open(f"{TEST_DIR}/tgt.txt", encoding="utf-8") as f:
    tgt_texts = f.read().splitlines()

with open("../tokenizer_src.pkl", "rb") as f:
    tokenizer_src = pickle.load(f)

with open("../tokenizer_tgt.pkl", "rb") as f:
    tokenizer_tgt = pickle.load(f)

sos_id = tokenizer_tgt.word_index["<sos>"]
eos_id = tokenizer_tgt.word_index["<eos>"]


model = load_model(MODEL_PATH)


encoder_inputs = model.input[0]
encoder_outputs, state_h, state_c = model.get_layer("encoder_lstm").output

encoder_model = Model(
    encoder_inputs,
    [encoder_outputs, state_h, state_c]
)


decoder_inputs = model.input[1]

decoder_embedding = model.get_layer("decoder_embedding")
decoder_lstm = model.get_layer("decoder_lstm")
output_dense = model.get_layer("output_dense")

decoder_state_input_h = Input(shape=(HID_DIM,))
decoder_state_input_c = Input(shape=(HID_DIM,))
encoder_outputs_input = Input(shape=(None, HID_DIM))

decoder_emb = decoder_embedding(decoder_inputs)

decoder_outputs, state_h_new, state_c_new = decoder_lstm(
    decoder_emb,
    initial_state=[decoder_state_input_h, decoder_state_input_c]
)

# Attention
attention_scores = Dot(axes=[2, 2])([decoder_outputs, encoder_outputs_input])
attention_weights = Activation("softmax")(attention_scores)
context = Dot(axes=[2, 1])([attention_weights, encoder_outputs_input])

decoder_combined = Concatenate(axis=-1)([context, decoder_outputs])
decoder_outputs = output_dense(decoder_combined)

decoder_model = Model(
    [
        decoder_inputs,
        encoder_outputs_input,
        decoder_state_input_h,
        decoder_state_input_c
    ],
    [
        decoder_outputs,
        state_h_new,
        state_c_new
    ]
)


def translate(input_seq):
    enc_out, h, c = encoder_model.predict(input_seq, verbose=0)

    target_seq = np.array([[sos_id]])
    decoded_sentence = []

    for _ in range(MAX_LEN):
        output_tokens, h, c = decoder_model.predict(
            [target_seq, enc_out, h, c],
            verbose=0
        )

        sampled_id = np.argmax(output_tokens[0, -1, :])
        sampled_word = tokenizer_tgt.index_word.get(sampled_id, "<unk>")

        if sampled_word == "<eos>":
            break

        decoded_sentence.append(sampled_word)
        target_seq = np.array([[sampled_id]])

    return " ".join(decoded_sentence)


for i in range(5):
    src = src_texts[i]
    ref = tgt_texts[i]
    hyp = translate(encoder_input_test[i:i+1])

    print("SRC :", src)
    print("REF :", ref)
    print("HYP :", hyp)
    print("=" * 60)
 
