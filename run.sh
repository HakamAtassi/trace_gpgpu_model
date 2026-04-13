ACCELSIM_FRAMEWORK=/root/Repos/shared/accel-sim-framework
ACCELSIM_DATA=/accel-sim
export CUDA_INSTALL_PATH=/usr/local/cuda
export PATH=$CUDA_INSTALL_PATH/bin:$PATH
export CUDA_VISIBLE_DEVICES=0

#MODEL="meta-llama/Llama-3.2-1B"
MODEL="zai-org/GLM-5.1"
#MODEL="MiniMaxAI/MiniMax-M2.5"
#MODEL="Qwen/Qwen3.5-397B-A17B"

LAYERS="0:4"       # slice notation: 0:4 = layers 0-3, 4:6 = layers 4-5, "all" = every layer
SEQ_LEN=112
OUT_TOKENS=16

# generate context (no tracing)
python3 generate_wl.py --cmd context --seq_len $SEQ_LEN --model "$MODEL" --layers $LAYERS --min_tokens $OUT_TOKENS --max_tokens $OUT_TOKENS

# trace decode
#LD_PRELOAD=$ACCELSIM_FRAMEWORK/util/tracer_nvbit/tracer_tool/tracer_tool.so \
python3 generate_wl.py --cmd decode --seq_len $SEQ_LEN --model "$MODEL" --layers $LAYERS --min_tokens $OUT_TOKENS --max_tokens $OUT_TOKENS > out.txt

#mkdir -p "$MODEL/decode/ctx=${SEQ_LEN}-out=${OUT_TOKENS}"
#mv traces/ "$MODEL/decode/ctx=${SEQ_LEN}-out=${OUT_TOKENS}/"
