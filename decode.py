from transformers import DynamicCache
import torch


def run(model, tokenizer, min_tokens: int, max_tokens: int, to_decode):
    """Runs decode using a previously generated KV-cache context."""
    for key, value in to_decode.items():
        if isinstance(value, torch.Tensor):
            to_decode[key] = value.to(model.device)

    gpu_cache = DynamicCache(config=model.config)
    for i, layer in enumerate(to_decode["past_key_values"]):
        K = layer[0].to(model.device)
        V = layer[1].to(model.device)
        gpu_cache.update(key_states=K, value_states=V, layer_idx=i)


    with torch.no_grad():
        outputs = model.generate(**to_decode, use_cache=True, do_sample=False, return_dict_in_generate=True, max_new_tokens=max_tokens, min_new_tokens=min_tokens)

    return outputs

