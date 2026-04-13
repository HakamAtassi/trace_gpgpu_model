ACCELSIM_FRAMEWORK=/root/Repos/shared/accel-sim-framework
ACCELSIM_DATA=/accel-sim
export CUDA_INSTALL_PATH=/usr/local/cuda
export PATH=$CUDA_INSTALL_PATH/bin:$PATH
export CUDA_VISIBLE_DEVICES=0



# part 1
# file 1: trace decode for first 12 samples

# part 2:
# file 1: generate context
# decode for wikitext with offline unsimulated context. 



#LD_PRELOAD=$ACCELSIM_FRAMEWORK/util/tracer_nvbit/tracer_tool/tracer_tool.so python3 generate_wl.py --cmd decode --seq_len 32 --model "meta-llama/Llama-3.2-1B" --num_layers 1 --min_tokens 32 --max_tokens 32


# for a single layer, you want to run decode for 1024 tokens


# generate context
python3 generate_wl.py --cmd context --seq_len 112 --model "meta-llama/Llama-3.2-1B" --num_layers 4 --min_tokens 16 --max_tokens 16

LD_PRELOAD=$ACCELSIM_FRAMEWORK/util/tracer_nvbit/tracer_tool/tracer_tool.so python3 generate_wl.py --cmd decode --seq_len 112 --model "meta-llama/Llama-3.2-1B" --num_layers 4 --min_tokens 16 --max_tokens 16 > out.txt
mkdir -p meta-llama/Llama-3.2-1B/decode/ctx=112-out=16
mv traces/ meta-llama/Llama-3.2-1B/decode/ctx=112-out=16/



#python3 generate_wl.py --cmd context --seq_len 32 --model "Qwen/Qwen3-1.7B" --num_layers all --min_tokens 1024 --max_tokens 1024 > out.txt
#LD_PRELOAD=$ACCELSIM_FRAMEWORK/util/tracer_nvbit/tracer_tool/tracer_tool.so python3 generate_wl.py --cmd decode --seq_len 32 --model "Qwen/Qwen3-1.7B" --num_layers all --min_tokens 1024 --max_tokens 1024 > out.txt
#mkdir -p Qwen/Qwen3-1.7B/decode-ctx=32,out=1024
#mv traces/ Qwen/Qwen3-1.7B/decode-ctx=32,out=1024/

