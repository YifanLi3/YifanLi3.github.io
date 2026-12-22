# 第 8 章 Prefill-Decode Disaggregation
Prefill-Decode Disaggregation（简称 PD Disaggregation 或 PD 分离） 是 LLM Inference 中一种重要的分布式推理架构。它的核心思想是：将 Prefill 和 Decode 放在不同的 GPU 或 GPU 集群上执行，通过高速网络传输 KV Cache，让两种计算任务独立调度、独立扩容和独立优化。要理解这个架构，首先要理解为什么 Prefill 和 Decode 不适合一直放在一起执行。

## 1. Prefill 和 Decode 的区别
| 特征 | Prefill | Decode |
| --- | --- | --- |
| 每个 Request 单次处理 | 大量 tokens | 通常 1 个 token |
| 矩阵运算 | 大规模 GEMM | 小 batch 时接近 GEMV |
| 主要瓶颈 | 通常 Compute Bound | 通常 Memory Bound |
| GPU 算力利用率 | 较高 | 小 batch 时较低 |
| Arithmetic Intensity | 较高 | 较低 |
| 核心性能指标 | TTFT | TPOT / ITL |
| KV Cache | 大量建立 | 持续读取、逐步追加 |
| 优化重点 | 算力、并行计算 | 带宽、Batching、Cache |

几个问题：
- Prefill 是 Compute Bound，而 Decode 是 Memory Bound
- Prefill-Decode Interference（可以用continuous batching和chunked profill缓解）

## 2. PD Disaggregation 架构

随着 Context Length 增加，KV Cache Transfer 可能成为非常严重的瓶颈

## 3. KV Cache 是怎么传输的？
![传统传输方式 vs GPUDirect RDMA](/images/gpudirect-rdma.png)
但是这种方式需要多次内存复制，还需要 CPU 参与数据搬运。

同一台机器内部可以使用 CUDA P2P，通过 NVLink 或 PCIe 传输。跨机器更高效的方式是使用 GPUDirect RDMA。

## 4. 如何进一步优化 KV Cache Transfer？
### Layer-wise Transfer
不一定要等整个 Prefill 完成后，才开始传输 KV Cache。当 Prefill GPU 计算下一层时，上一层的 KV Cache 可以异步传输。
![Compute-Communication Overlap](/images/compute-communication-overlap.png)
这和 Distributed Inference 中经常提到的 Compute-Communication Overlap 是同一个优化思想。

### KV Cache Quantization
将 BF16 KV Cache 转换为 FP8 或 INT8。理论上可以减少约 50% 的 KV 数据传输量，但需要考虑量化精度、scale metadata 和量化计算开销。

### Block-wise Transfer
结合 PagedAttention，不一定需要传输一整块连续的 KV Cache。可以按照 Block 进行传输

### Prefix Cache Reuse
如果 Decode Worker 已经拥有部分相同 Prefix 的 KV Cache，那么可以只传输缺失部分。

## 5. Prefill 和 Decode 可以使用不同的 Parallelism 吗？
可以，这也是 PD Disaggregation 非常重要的优势。但是，如果 TP Size 不同，就可能产生 KV Cache Resharding 的问题。

## 6. 如何决定 Prefill GPU 和 Decode GPU 的数量？
取决于实际 workload。

如果用户输入很长，但输出很短，例如文档分类、信息提取，Prefill 的压力可能更大。如果用户输入较短，但输出非常长，例如代码生成、Reasoning Model，Decode 的压力可能更大。可以通过 Benchmark 测量两个 Pool 的实际处理能力。
实际生产环境还需要根据以下指标动态调整 Pool Size：
- Waiting Requests。
- Prefill Queue Length。
- Decode Active Requests。
- KV Cache Utilization。
- TTFT P99。
- TPOT P99。
- Network Bandwidth Utilization。

## PD Disaggregation 的缺点
| 问题 | 原因 |
| --- | --- |
| KV Transfer Overhead | 长 Context 需要传输大量数据 |
| Model Weight Duplication | 两个 Pool 都需要部署模型权重 |
| Resource Fragmentation | Prefill 空闲时，Decode 可能已经过载 |
| Scheduling Complexity | 需要同时管理两个 Pool |
| KV Cache Resharding | 不同 TP Size 或 Cache Layout |
| Fault Tolerance | 传输失败、Worker Crash、资源回收 |
| Load Imbalance | Input 和 Output 长度不断变化 |
| TTFT / ITL Overhead | KV 交接可能增加首 token 或后续 token 的等待时间 |