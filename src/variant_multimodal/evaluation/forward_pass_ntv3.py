# Starting in a straightforward way, to be ported to the whole repo structure in due time
#  uv run src/variant_multimodal/evaluation/forward_pass_ntv3.py


import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
import os
from huggingface_hub import get_token

hf_token = get_token()
repo = "InstaDeepAI/NTv3_pretrained"
model = AutoModelForMaskedLM.from_pretrained(
    repo, trust_remote_code=True, token=hf_token
).eval()
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True, token=hf_token)

# The input length must be a multiple of 128.
sequence = "ACGT" * 256

# add_special_tokens=False: the model reads a genomic window, so one base is one
# token and nothing is prepended.
batch = tokenizer([sequence], return_tensors="pt", add_special_tokens=False)

with torch.no_grad():
    out = model(**batch)

print(out.embedding.shape)  # (1, 1024, 1024)  one vector per base
print(out.logits.shape)  # (1, 1024, 11)    masked-token prediction
