"""USAGE

python3 --cmd decode --seq_len 32 --model "meta-llama/Llama-3.2-1B" --num_layers 1 --min_tokens 32 --max_tokens 32

"""


import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import context, decode, prefill
import torch
import pickle
from typing import Union

parser = argparse.ArgumentParser()

# general model and run parameters
parser.add_argument("--cmd", type=str, default="generate_context", choices=["context", "prefill", "decode"])
parser.add_argument("--model", type=str) # model to run
parser.add_argument("--dataset", type=str) # dataset to run
parser.add_argument("--num_layers") # number of layers in the model to run


##############################################
## ARGUMENTS FOR OFFLINE CONTEXT GENERATION ## 
##############################################
parser.add_argument("--seq_len", type=int) # number of tokens to prefill per user
#parser.add_argument("--batch_size", type=int) # number of users the prefill is for. 


####################################
## ARGUMENTS FOR PREFILL (ONLINE) ## 
####################################
# Note: when doing online prefill, since the result wont actually go anywhere, num users/batch size is irrelevant. 
#parser.add_argument("--seq_len", type=int) # number of tokens to prefill


###################################
## ARGUMENTS FOR DECODE (ONLINE) ## 
###################################
#parser.add_argument("--batch_size", type=int) # number of users to decode
parser.add_argument("--max_tokens", type=int) # min number of tokens to generate
parser.add_argument("--min_tokens", type=int) # max number of tokens to generate



##################
## SCRIPT START ##
##################

def lobotomize(model, num_layers: str = "-1"):
    """Remove all but num_layers from the model to speed up simulation."""

    if num_layers == "all":
        return model

    try:
        n = int(num_layers)
    except ValueError:
        raise ValueError("num_layers must be an integer string or 'all' (lowercase)")

    if n < 0:
        raise ValueError("num_layers must be non-negative or 'all'")

    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise AttributeError("model.model.layers does not exist")

    model.model.layers = model.model.layers[:n]
    model.config.num_hidden_layers = n


    return model

if __name__ == "__main__":
    args = parser.parse_args()

    ########################
    # init model and stuff #
    ########################

    #dataset_name = args.dataset.strip("/")[-1]

    model_name = None   
    if(args.model != None):
        model_name = args.model.strip("/")[-1]
        model = AutoModelForCausalLM.from_pretrained(args.model, low_cpu_mem_usage=True).half()
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(args.model)

        model = lobotomize(model, num_layers=args.num_layers)

        iteration_counter = {"n": 0}

        def lm_head_hook(module, inputs, output):
            iteration_counter["n"] += 1
            print(f"iteration {iteration_counter['n']} done")

        hook_handle = model.lm_head.register_forward_hook(lm_head_hook)


    device = "cuda:0"
    model = model.to(device)

    if args.cmd == "context":
        context.run(model = model, 
                    tokenizer = tokenizer, 
                    seq_len=args.seq_len)

    elif args.cmd == "prefill":
        prefill.run(model = model, 
                    tokenizer = tokenizer, 
                    seq_len=args.seq_len,
                    num_layers = args.num_layers)

    elif args.cmd == "decode":
        # read context in 
        with open("pickle/to_decode.pkl", "rb") as f:
            to_decode = pickle.load(f)


        # pass it to the model and decode. 
        decode.run(model=model, tokenizer=tokenizer, 
                to_decode = to_decode,
                min_tokens=args.min_tokens, max_tokens=args.max_tokens)

    else:
        raise ValueError("args.cmd invalid. Must be context, prefill or decode.")

