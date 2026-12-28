# MemT-1.0-Flash A5 BF16 MegaMoE 优化说明（2026-12-28）

分支：`a5/bf16-megamoe-opt`（基于 `npu-950-poc-adapt`）。配套 SGLang 分支：`Alexhaoge/sglang` 的 `a5/bf16-megamoe-opt`。

## 改造概要

- 保留同事 ZhuYajun 的全量 43 层 BF16 方案（2 机 16 卡，TP16/attn-DP16/EP16）。
- MoE 改为 SGLang Ascend 950 的 `ascend_ops` 路径：`prefill=fused_op, decode=fused_op`（A5 MegaMoE，BF16 A16W16）。
- 相关依赖与 patch：
  - `cann_ops_transformer` 需更新到 `ops-transformer` 的 `dda9bf35`（`4e11ab265^`，兼容 CANN 9.2.0 头文件，含 A5 A16W16 MegaMoE 支持）重新构建的 torch_extension 包。
  - MegaMoE operator 需用同一 revision 编译（`bash build.sh --pkg --soc=ascend950 --ops=mega_moe -j16`），并安装为 `custom_transformer` vendor op。
  - SGLang 分支 `a5/bf16-megamoe-opt`（3 个提交）：BF16 MegaMoE fused_op、BF16 workspace 预分配、EP16 权重加载/通信/prewarm/logprob 环境开关、FuseEP 可选 scale。
- 启动脚本：`inference/start_memt_flash_a5_bf16_megamoe.sh`（两节点分别设 `NODE_RANK=0/1` 与 `HCCL_IF_IP`；模型路径、NIC、状态目录等可用环境变量覆盖）。

## 关键环境变量（默认值见启动脚本）

| 变量 | 值 | 原因 |
|---|---|---|
| `SGLANG_WEIGHT_LOADER_MAX_WORKERS` | 1 | EP16 下多进程 × 多线程大块 H2D memcpy 触发 `aclrtMemcpy 507899 / drvMemcpy internal error` |
| `MEMT_SKIP_HCCL_DP_PREWARM` | 1 | EP16 下原 HCCL DP prewarm 报 `hcclGetRootInfo error 19` |
| `HCCL_BUFFSIZE` / `DEEPEP_HCCL_BUFFSIZE` | 1024 | ascend_ops MC2/MegaMoE 的对称窗口不足会 `Get WinSize failed`（约 1GB/组） |
| `HCCL_OP_EXPANSION_MODE` | AIV | 文档建议，供 AIV 调度 |
| `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | 16 | decode MegaMoE 对称 buffer capacity；必须 ≥ 每 rank decode 行数 |
| `--max-prefill-tokens` | 4096 | fused prefill capacity；2 机 16 卡下 provider buffer 约 3.884GB，KV 池需在预分配后 sizing |
| `--mem-fraction-static` | 0.90 | 预分配 buffer 后仍可行；0.84 会因无 KV 空间启动失败 |
| `SGLANG_NPU_DISABLE_FAST_INPUT_LOGPROBS` | 仅精度抓取时设 1 | A5 上 `row_logsumexp_topk` Triton kernel UB 溢出；慢路径用于 logprob 对照 |

## 实机结果（125/126，各 8×Ascend950PR/86GB）

1K 输入 / 1K 输出（baseline=TP16/EP1/none，pf4k=EP16 + fused prefill/decode，max-prefill-tokens=4096）：

| 配置 | 输出 tok/s | TTFT | TPOT |
|---|---:|---:|---:|
| baseline c1 | 6.24 | 0.205s | 0.1601s |
| pf4k c1 | **7.26 (+16.3%)** | 0.155s | **0.1378s** |
| baseline c16 | 89.31 | 0.581s | 0.1787s |
| pf4k c16 | **105.45 (+18.1%)** | 0.391s | **0.1515s** |

1K/128：c16 baseline 87.63 → pf4k **104.12 tok/s**；c32 176.53 → **206.00 tok/s**。4K/128 c16：86.07 tok/s（baseline 87.34），不再 OOM，但 prefill TTFT 4.44s 仍高于 baseline 1.67s。低并发延迟最佳为 `prefill=alltoallv, decode=fused_op`（capacity 16）：c1 8.06 tok/s、TPOT 0.1230s。

精度（对同事 BF16 baseline、4 条随机 token-id prompts）：logprob 相对 L2 1.10%（<5% 通过）；teacher-forced token 一致率 98.93%（门限 99%，差 0.07pp，borderline）；无 GPU 参考，POC 外部评测 harness 未执行。详情与全部日志见内部调研报告。

## 已知边界

- 1K/1K、1K/128 的 1K 上下文覆盖较多；4K×4K、c48、32K 未跑；torch_npu profiler 未采。
- SGLang docs 的 `SGLANG_NPU_USE_MULTI_STREAM/SGLANG_SET_CPU_AFFINITY/TASK_QUEUE_ENABLE/expandable_segments` 组合只改善 c1、c16/c32 明显变差，默认未启用。
- `--enable-dp-lm-head`、overlap schedule、decode graph 被 MemT validation 限制，未启用。
- 依赖 `custom_transformer` vendor op 与更新后的 `cann_ops_transformer` 包；原始容器镜像的 built-in 版本在 Ascend950 上仅支持 MXFP MegaMoE，不支持 BF16。
