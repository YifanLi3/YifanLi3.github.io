# 第 4 章 Continuous Batching

## Reference

https://www.anyscale.com/blog/continuous-batching-llm-inference

## 1. Overview

由于大语言模型（LLMs）在 GPU 上运行时会消耗大量内存和计算资源，所以在实际应用中，**推理（serving）成本往往是整个系统成本的主要部分。**很多机器学习工程师把 LLM 当成“黑盒”，认为优化只能通过模型内部手段，比如：

- 量化（quantization）
- 写自定义 CUDA 核函数（custom CUDA kernels）

但其实并不完全是这样。因为 LLM 是“一个 token 一个 token 地生成”的，而且在推理时，很多情况是**受内存限制**而不是计算瓶颈（memory-bound, not compute-bound），所以，**在系统层面还有一些意想不到的优化手段**

- 批处理（batching）相关的优化，这类优化在真实工作负载中可以带来 10 倍甚至更大的性能提升
- Continuous batching

## **2. LLM Batching**

想真正释放 GPU 的计算力，**关键不是光看 FLOPS，而是让更多请求一起跑 → 用好 Batching** 配合 continuous batching、PagedAttention、FlashAttention，就能做到真正的推理加速。

### **2.1 Naive batching / static batching**

"生成完”的请求还占据了 batch 的位置 → 白白浪费 GPU 算力。" 是为什么，为什么batch里一个request和answer的长度会对应gpu算力？

在每一轮推理中，**batch 中每个请求都必须参与一次 forward pass**，而 GPU 的 kernel 是按照 **batch size × sequence length（token数）** 来执行的。如果某个请求已经生成完了，它还占着位置不干活，GPU kernel 还是会给它分配计算空间，就浪费了算力。

### **2.2 内存消耗与 batch size 的关系**

Memory used ≈ 模型大小（常量） + tokens 数 × 每 token 占用空间

**示例：13B 模型 + A100（40GB）**

- 模型参数占 26GB（常驻显存）；
- 剩下可用 14GB；
- 每 token 约占用 1MB；
- 所以最多能 hold 14k 个 tokens（=所有 batch × 序列长度）；
- 若每条序列长度为 512 → 最多 batch size ≈ 28；
- 若序列长度为 2048 → 最多 batch size ≈ 7；
- 实际上要留出中间计算空间，**实际 batch size 更小**。

### **所以：**

- 你越想一次处理多条请求（batch大），就必须牺牲序列长度；
- 或者你序列长，就必须减少 batch size；
- → 这是 LLM 推理优化的核心 trade-off！

## 3. Continuous batching

不是改模型，也不是改权重，它是改变**如何调度多个请求**进入模型：

- 原本是一个 batch 执行完再换一个；
- Continuous batching 是“动态追加请求、混合执行”，**始终保持 GPU 忙碌、KV Cache 紧凑**；每一拍都可以有新请求加入 batch，结束的请求也可以随时离开，不用像静态批那样整批一起开始、一起结束。
- 结果：**显著减少 idle 内存、提升 batch 利用率、降低平均延迟**。

### 3.1 continuous batching可以解决的问题

| **问题** | **静态批** | **连续批（独占）** | **连续批 + chunked prefill** |
| --- | --- | --- | --- |
| decode 阶段：有人先生成完，位置空着 | 浪费 | 解决 | 解决 |
| decode 阶段：新请求要等整批结束 | 要等 | 解决 | 解决 |
| prefill 阶段：长 prompt 卡住所有人 | 卡 | **还是卡** | 解决 |

### 3.2 continuous batching的问题

prefill 和 decode 混在同一个 forward 里：短请求的 decode 跟 长请求 的 prefill 一起算，要等整个 forward 跑完才能一起出结果。GPU 是一拍接一拍地跑 forward 的，一个 decode 请求每拍最多只能出 1 个字。