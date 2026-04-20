from variant_multimodal.training.data import split_sequences


def test_split_sequence_is_deterministic():
    seqs = ["seq0", "seq1", "seq2", "seq3", "seq4", "seq5"]

    first_train, first_val = split_sequences(
        seqs=seqs,
        validation_split=0.33,
        seed=42,
    )
    second_train, second_val = split_sequences(
        seqs=seqs,
        validation_split=0.33,
        seed=42,
    )

    assert first_train == second_train
    assert first_val == second_val
    assert len(first_val) == 1
    assert sorted(first_train + first_val) == sorted(seqs)
