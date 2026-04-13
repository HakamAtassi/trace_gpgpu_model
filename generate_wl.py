"""USAGE

# run all layers
python3 generate_wl.py --cmd decode --seq_len 32 --model "meta-llama/Llama-3.2-1B" --layers all --min_tokens 32 --max_tokens 32

# run only layers 4-5
python3 generate_wl.py --cmd decode --seq_len 32 --model "meta-llama/Llama-3.2-1B" --layers 4:6 --min_tokens 32 --max_tokens 32

# run first 3 layers
python3 generate_wl.py --cmd decode --seq_len 32 --model "meta-llama/Llama-3.2-1B" --layers 0:3 --min_tokens 32 --max_tokens 32

"""

import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import context, decode, prefill
import torch
import pickle

parser = argparse.ArgumentParser()
parser.add_argument("--cmd", type=str, choices=["context", "prefill", "decode"], required=True)
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--layers", type=str, default="all",
                    help="Layer slice to keep. 'all' for every layer, or start:stop (e.g. 4:6 for layers 4-5)")
parser.add_argument("--seq_len", type=int, required=True)
parser.add_argument("--min_tokens", type=int)
parser.add_argument("--max_tokens", type=int)


def lobotomize(model, layers: str = "all"):
    """Slice the model down to only the specified layers.

    Args:
        layers: 'all' to keep every layer, or 'start:stop' slice notation
                (e.g. '4:6' keeps layers 4 and 5).
    """
    if layers == "all":
        return model

    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise AttributeError("model.model.layers does not exist")

    if ":" in layers:
        parts = layers.split(":")
        start = int(parts[0]) if parts[0] else None
        stop = int(parts[1]) if parts[1] else None
        sliced = model.model.layers[start:stop]
    else:
        n = int(layers)
        sliced = model.model.layers[:n]

    model.model.layers = sliced
    model.config.num_hidden_layers = len(sliced)
    return model


if __name__ == "__main__":
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model, low_cpu_mem_usage=True).half()
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    model = lobotomize(model, layers=args.layers)

    iteration_counter = {"n": 0}

    def lm_head_hook(module, inputs, output):
        iteration_counter["n"] += 1
        print(f"iteration {iteration_counter['n']} done")

    model.lm_head.register_forward_hook(lm_head_hook)

    device = "cuda:0"
    model = model.to(device)

    if args.cmd == "context":
        context.run(model=model, tokenizer=tokenizer, seq_len=args.seq_len)

    elif args.cmd == "prefill":
        prefill.run(model=model, tokenizer=tokenizer, seq_len=args.seq_len)

    elif args.cmd == "decode":
        with open("pickle/to_decode.pkl", "rb") as f:
            to_decode = pickle.load(f)
        outputs = decode.run(model=model, tokenizer=tokenizer,
                             to_decode=to_decode,
                             min_tokens=args.min_tokens, max_tokens=args.max_tokens)
        print(tokenizer.decode(outputs.sequences[0], skip_special_tokens=True))

