import numpy as np
import pickle
import os
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import os

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'



EMB_DIM = 256
HID_DIM = 512
BATCH_SIZE = 64
EPOCHS = 30
MAX_VOCAB = 30000

TRAIN_DIR = "../data/train"
VAL_DIR = "../data/val"
SAVE_DIR = "../saved_models"

os.makedirs(SAVE_DIR, exist_ok=True)


encoder_input_train = np.load(f"{TRAIN_DIR}/encoder_input.npy")
decoder_input_train = np.load(f"{TRAIN_DIR}/decoder_input.npy")
decoder_target_train = np.load(f"{TRAIN_DIR}/decoder_target.npy")

encoder_input_val = np.load(f"{VAL_DIR}/encoder_input.npy")
decoder_input_val = np.load(f"{VAL_DIR}/decoder_input.npy")
decoder_target_val = np.load(f"{VAL_DIR}/decoder_target.npy")

encoder_input_train = encoder_input_train.astype("int32")
decoder_input_train = decoder_input_train.astype("int32")
decoder_target_train = decoder_target_train.astype("int32")

encoder_input_val = encoder_input_val.astype("int32")
decoder_input_val = decoder_input_val.astype("int32")
decoder_target_val = decoder_target_val.astype("int32")

decoder_target_train = np.expand_dims(decoder_target_train, -1)
decoder_target_val = np.expand_dims(decoder_target_val, -1)

print("Train shapes:")
print(encoder_input_train.shape, decoder_input_train.shape, decoder_target_train.shape)
print("Val shapes:")
print(encoder_input_val.shape, decoder_input_val.shape, decoder_target_val.shape)


with open("../tokenizer_src.pkl", "rb") as f:
    tokenizer_src = pickle.load(f)

with open("../tokenizer_tgt.pkl", "rb") as f:
    tokenizer_tgt = pickle.load(f)

vocab_size_src = min(MAX_VOCAB, len(tokenizer_src.word_index) + 1)
vocab_size_tgt = min(MAX_VOCAB, len(tokenizer_tgt.word_index) + 1)

print("Vocab src:", vocab_size_src)
print("Vocab tgt:", vocab_size_tgt)


encoder_inputs = Input(shape=(None,), name="encoder_inputs")
encoder_emb = Embedding(
    vocab_size_src,
    EMB_DIM,
    mask_zero=True,
    name="encoder_embedding"
)(encoder_inputs)

encoder_lstm = LSTM(
    HID_DIM,
    return_state=True,
    name="encoder_lstm",
    recurrent_dropout=0.1,
)

_, state_h, state_c = encoder_lstm(encoder_emb)
encoder_states = [state_h, state_c]

decoder_inputs = Input(shape=(None,), name="decoder_inputs")
decoder_emb = Embedding(
    vocab_size_tgt,
    EMB_DIM,
    mask_zero=True,
    name="decoder_embedding"
)(decoder_inputs)

decoder_lstm = LSTM(
    HID_DIM,
    return_sequences=True,
    return_state=True,
    name="decoder_lstm",
    recurrent_dropout=0.1,
)

decoder_outputs, _, _ = decoder_lstm(
    decoder_emb,
    initial_state=encoder_states
)

decoder_dense = Dense(vocab_size_tgt, activation="softmax", name="decoder_dense")
decoder_outputs = decoder_dense(decoder_outputs)

model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


checkpoint = ModelCheckpoint(
    filepath=f"{SAVE_DIR}/seq2seq_basic.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)


history = model.fit(
    [encoder_input_train, decoder_input_train],
    decoder_target_train,
    validation_data=(
        [encoder_input_val, decoder_input_val],
        decoder_target_val
    ),
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

print("Training terminé.")
