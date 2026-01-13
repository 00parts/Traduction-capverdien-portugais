import numpy as np
from inference_attention import translate
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction



encoder_input_test = np.load("../data/test/encoder_input.npy")

with open("../data/test/tgt.txt", encoding="utf-8") as f:
    references = [line.strip().split() for line in f]

MAX_TEST = 500  

#traductions
hypotheses = []


encoder_input_test = encoder_input_test[:MAX_TEST]
references = references[:MAX_TEST]


for i in range(len(encoder_input_test)):
    if i % 50 == 0:
        print(f"{i}/{len(encoder_input_test)}")

    input_seq = encoder_input_test[i:i+1]
    translation = translate(input_seq)
    hypotheses.append(translation)

#score bleu


smooth = SmoothingFunction().method4

bleu = corpus_bleu(
    [[ref] for ref in references],
    hypotheses,
    smoothing_function=smooth
)

print(f"BLEU score: {bleu:.4f}")

