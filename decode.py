import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import context, decode, prefill
import torch

def run(model, tokenizer, 
        min_tokens:int, max_tokens:int,
        to_decode
        ):
    """Creates a context to be used by online decoding in simulation"""

    for key, value in to_decode.items():
        if isinstance(value, torch.Tensor):
            to_decode[key] = value.to(model.device)



    # Create new cache on GPU  
    gpu_cache = DynamicCache(config=model.config)  
    #gpu_cache = gpu_cache.to(model.device)  

    print(len(to_decode["past_key_values"]))

    #print(to_decode["past_key_values"])
  
    # Copy data from old cache  
    for i, layer in enumerate(to_decode["past_key_values"]):  
        #print(layer)
        K = layer[0].to(model.device)  
        V = layer[1].to(model.device)  
        gpu_cache.update(key_states=K, value_states=V, layer_idx=i)




    with torch.no_grad():
        outputs = model.generate(**to_decode, use_cache=True, do_sample=False, return_dict_in_generate=True, max_new_tokens=max_tokens, min_new_tokens=min_tokens)

    return outputs

