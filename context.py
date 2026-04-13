import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import context, decode, prefill
import torch
import pickle

def run(model, tokenizer, 
        seq_len:int,
        ):
    """Creates a context to be used by online decoding in simulation"""


    model_inputs = tokenizer("Hello, world!"*seq_len, return_tensors="pt")

    model_inputs["input_ids"] = model_inputs["input_ids"][:, :seq_len]


    for key, value in model_inputs.items():
        if isinstance(value, torch.Tensor):
            model_inputs[key] = value.to(model.device)



    with torch.inference_mode():
        outputs_1b = model.generate(**model_inputs, use_cache=True, do_sample=False, return_dict_in_generate=True, max_new_tokens=1)




    to_decode = {**model_inputs}
    to_decode["input_ids"] = torch.cat((outputs_1b.sequences[:, -1:], model_inputs["input_ids"]), dim=1)
    to_decode["attention_mask"] = torch.nn.functional.pad(
        model_inputs["attention_mask"],
        (0, outputs_1b.sequences.shape[1]),
        mode="constant",
        value=1,
    )

    to_decode["past_key_values"] = outputs_1b.past_key_values
    cache_length_1b = outputs_1b.past_key_values.get_seq_length()

    to_decode["cache_position"] = torch.arange(
        cache_length_1b,
        cache_length_1b + model_inputs["input_ids"].shape[1],
        dtype=torch.int64,
        device=model.device,
    )



    # save KV
    with open("pickle/to_decode.pkl", "wb") as f:
        pickle.dump(to_decode, f)
