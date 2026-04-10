from scripts.embeddings.configs.base import EmbeddingConfig

CONFIGS = {
      "default": EmbeddingConfig(
          dataset_name="seqs",
          dataset_format="parquet",
          seq_types=["ref", "alt"],
          model_name="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
          batch_size=32,
      ),
      "small_batch": EmbeddingConfig(
          dataset_name="seqs",
          dataset_format="parquet",
          seq_types=["ref", "alt"],
          model_name="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
          batch_size=8,
      ),
  }