from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch
import polars as pl
from pathlib import Path

FILE_FORMAT: str = "parquet"
FILE_NAME: str = f"seqs.{FILE_FORMAT}"
OUTPUT_FOLDER: Path = Path(__file__).resolve().parent / "data"
OUTPUT_PATH: Path = OUTPUT_FOLDER / FILE_NAME

def load_file() -> pl.DataFrame:
    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(f"File not found: {OUTPUT_PATH}")
    if FILE_FORMAT == "parquet":
        return pl.read_parquet(OUTPUT_PATH)
    elif FILE_FORMAT == "csv":
        return pl.read_csv(OUTPUT_PATH)
    else:
        raise ValueError(f"Unsupported file format: {FILE_FORMAT}")

def tokenize_seqs(seqs: list[str], max_length: int) -> torch.Tensor:
    input_ids = tokenizer.batch_encode_plus(seqs, return_tensors="pt", padding="max_length", max_length = max_length)["input_ids"]
    return input_ids

def get_outputs(input_ids: torch.Tensor) -> torch.Tensor:
    attention_mask = input_ids != tokenizer.pad_token_id
    outputs = model(
        input_ids,
        attention_mask=attention_mask,
        encoder_attention_mask=attention_mask,
        output_hidden_states=True,
        return_dict=True,
    )
    
    embeddings = outputs.hidden_states[-1]   # [B, T, D]
    
    return embeddings


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-50m-multi-species", trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-50m-multi-species", trust_remote_code=True)
    
    seqs = load_file()
    
    ref_seqs = seqs["ref"].to_list()
    
    ref_input_ids = tokenize_seqs(seqs=ref_seqs, max_length=tokenizer.model_max_length)
    
    ref_embeddings = get_outputs(ref_input_ids)
    
    print(ref_embeddings.shape)
    
    # max_length = tokenizer.model_max_length
    
    # input_ids = tokenize_seq()