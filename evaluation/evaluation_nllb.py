import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import sacrebleu
from tqdm import tqdm
import os
import random

os.environ["HF_HOME"] = "/data/projets_m2_2526/mplevenage/hf_cache"

MODEL_NAME = "facebook/nllb-200-distilled-600M"
SRC_LANG = "kea_Latn"
TGT_LANG = "eng_Latn"
BATCH_SIZE = 8
MAX_LENGTH = 200
DEVICE = "cuda"


#dataset
dataset = load_dataset(
    "michsethowusu/english-kabuverdianu_sentence-pairs_mt560",
    split="train"
)

src_sentences = dataset["kea"]
ref_sentences = dataset["eng"]

print(f"Loaded {len(src_sentences)} sentence pairs")


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)

tokenizer.src_lang = SRC_LANG
forced_bos_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)


hypotheses = []

for i in tqdm(range(0, len(src_sentences), BATCH_SIZE)):
    batch = src_sentences[i : i + BATCH_SIZE]

    inputs = tokenizer(
        batch,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=MAX_LENGTH
        )

    decoded = tokenizer.batch_decode(
        outputs, skip_special_tokens=True
    )
    hypotheses.extend(decoded)


with open("refs.en", "w", encoding="utf-8") as f:
    for r in ref_sentences:
        f.write(r.strip() + "\n")

with open("hyps.en", "w", encoding="utf-8") as f:
    for h in hypotheses:
        f.write(h.strip() + "\n")


bleu = sacrebleu.corpus_bleu(hypotheses, [ref_sentences])
chrf = sacrebleu.corpus_chrf(hypotheses, [ref_sentences])



for i in random.sample(range(len(src_sentences)), 10):
    print(f"Kabuverdianu : {src_sentences[i]}")
    print(f"Reference  : {ref_sentences[i]}")
    print(f"NLLB output: {hypotheses[i]}")
    print("-" * 60)


print("\n=== NLLB kea → en evaluation ===")
print(f"BLEU     : {bleu.score:.2f}")
print(f"chrF++   : {chrf.score:.2f}")
