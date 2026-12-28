#!/bin/bash
# Launch MemT-1.0-Flash on 2x8 Ascend 950 (A5) cards in BF16 with SGLang's
# Ascend MoE path (EP16 + ascend_ops + MegaMoE fused_op for prefill and decode).
#
# Required companion pieces (see doc/A5-BF16-MegaMoE-optimization.md):
#   * sglang branch a5/bf16-megamoe-opt (BF16 MegaMoE fused_op + BF16 workspace
#     preallocation)
#   * newer cann_ops_transformer + MegaMoE operator package from ops-transformer
#     (commit before 4e11ab265, compatible with CANN 9.2.0)
#
# Usage:
#   NODE_RANK=0 HCCL_IF_IP=192.168.45.125 bash inference/start_memt_flash_a5_bf16_megamoe.sh
#   NODE_RANK=1 HCCL_IF_IP=192.168.45.126 bash inference/start_memt_flash_a5_bf16_megamoe.sh
# Override MODEL_PATH / SGLANG_PYTHON_PATH / STATE_DIRECTORY / NIC / etc. via env.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:-/home/z30044324/IoA/MemT-1.0-Flash}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
MEMT_INFERENCE_PATH=${MEMT_INFERENCE_PATH:-$SCRIPT_DIR}
SGLANG_PYTHON_PATH=${SGLANG_PYTHON_PATH:-/home/z30044324/IoA/sglang/python}
STATE_DIRECTORY=${STATE_DIRECTORY:-/home/z30044324/IoA/memt-state}
PORT=${PORT:-30000}
MASTER_ADDR=${MASTER_ADDR:-192.168.45.125}
MASTER_PORT=${MASTER_PORT:-29520}
NODE_RANK=${NODE_RANK:-0}
NIC=${NIC:-enp34s0f1}
HCCL_IF_IP=${HCCL_IF_IP:-$MASTER_ADDR}
MAX_PREFILL_TOKENS=${MAX_PREFILL_TOKENS:-4096}
MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC:-0.90}
MOE_ASCEND_OPS_CONFIG=${MOE_ASCEND_OPS_CONFIG:-}
if [ -z "$MOE_ASCEND_OPS_CONFIG" ]; then
  MOE_ASCEND_OPS_CONFIG='{"prefill":"fused_op","decode":"fused_op"}'
fi

export LD_LIBRARY_PATH=/usr/local/Ascend/cann/opp/vendors/custom_transformer/op_api/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$SGLANG_PYTHON_PATH:$MEMT_INFERENCE_PATH:${PYTHONPATH:-}

export SGLANG_WEIGHT_LOADER_MAX_WORKERS=${SGLANG_WEIGHT_LOADER_MAX_WORKERS:-1}
export MEMT_SKIP_HCCL_DP_PREWARM=${MEMT_SKIP_HCCL_DP_PREWARM:-1}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1024}
export DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-1024}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-16}

export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export ASCEND_USE_FIA=1
export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=True
export SGLANG_OPT_FUSE_WQA_WKV=False
export SGLANG_OPT_USE_FUSED_HASH_TOPK=0
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_OPT_FUSE_MHC_POST_PRE=False
export MASTER_ADDR MASTER_PORT NODE_RANK NIC HCCL_IF_IP
export NNODES=${NNODES:-2}
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-60200}
export ASCEND_BASE_PORT=${ASCEND_BASE_PORT:-32100}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-300}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-300}
export GLOO_SOCKET_IFNAME=$NIC
export TP_SOCKET_IFNAME=$NIC
export HCCL_ALGO=${HCCL_ALGO:-level0:fullmesh}
export ASCEND_LOCAL_COMM_RES=${ASCEND_LOCAL_COMM_RES:-}
if [ -z "$ASCEND_LOCAL_COMM_RES" ]; then
  ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
fi
export HCCL_SOCKET_IFNAME=$NIC
export ASCEND_CONNECT_TIMEOUT=${ASCEND_CONNECT_TIMEOUT:-10000}
export ASCEND_TRANSFER_TIMEOUT=${ASCEND_TRANSFER_TIMEOUT:-10000}

exec python -m memt_sglang.launch \
  --model-path "$MODEL_PATH" \
  --port "$PORT" \
  --tp-size 16 --ep 16 --attn-dp-size 16 --enable-dp-attention-local-control-broadcast \
  --nnodes "$NNODES" --node-rank "$NODE_RANK" --dist-init-addr "$MASTER_ADDR:$MASTER_PORT" \
  --max-prefill-tokens "$MAX_PREFILL_TOKENS" \
  --state-directory "$STATE_DIRECTORY" \
  --max-sessions-per-rank 6 --max-inflight-commits-per-rank 1 \
  --min-kv-tokens 2048 --max-total-tokens 65536 \
  --max-running-requests 48 --context-length 16384 \
  --mem-fraction-static "$MEM_FRACTION_STATIC" --dtype bfloat16 \
  --kv-cache-dtype bfloat16 --sampling-backend pytorch \
  --moe-runner-backend triton --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config "$MOE_ASCEND_OPS_CONFIG" --disable-custom-all-reduce \
  --enable-streaming-session --stream-interval 1
