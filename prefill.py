import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import context, decode, prefill
import torch

def run(model, tokenizer, 
        seq_len:int,
        num_layers:int
        ):
    """Runs prefill (online) for a given number of sequence tokens"""
    
    # create pseudo input sequence(s)
    token_ids = tokenizer.encode("This is a sequence"*seq_len, add_special_tokens=False)[0:seq_len]
    inputs = torch.tensor(
        [token_ids],
        dtype=torch.long,
    )


    # now, you want to pass these inputs to the model for a single forward pass, generate the KVs, and save them
    with torch.no_grad():
        out = model(inputs, use_cache=True)

    return out