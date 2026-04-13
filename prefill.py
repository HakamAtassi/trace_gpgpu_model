import torch


def run(model, tokenizer, seq_len: int):
    """Runs prefill (online) for a given number of sequence tokens."""
    token_ids = tokenizer.encode("This is a sequence" * seq_len, add_special_tokens=False)[:seq_len]
    inputs = torch.tensor([token_ids], dtype=torch.long, device=model.device)

    with torch.no_grad():
        out = model(inputs, use_cache=True)

    return out