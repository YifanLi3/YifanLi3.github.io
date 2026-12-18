# **第 2 章 Benchmark**

## 1. 简介

**推理负载 Benchmark（Inference Workload Benchmark）**：评估已经部署的推理服务，在给定请求负载下测量 TTFT、TPOT、吞吐量、P99 延迟等工程指标。它关注的是模型“运行得快不快、稳不稳”，也常被称为 AI Infra Benchmark。

推理服务的指标分为两类：一类描述单个请求的响应速度，称为**延迟**；另一类描述系统的总体产出能力，称为**吞吐**。二者回答不同的问题，不能相互替代。

## 2. 延迟是什么

延迟（latency）是从单个用户的角度看：我的请求要等多久。比如：

- TTFC：多久听到第一段声音；
- 端到端延迟：多久拿到完整音频；
- p95 延迟：最慢的那 5% 请求要等多久。

先定义两个词：

- TTFT（time to first token）：从发请求到收到第一个 token 的时间。
- TPOT（time per output token）：之后每多生成一个 token 平均要多久。
- TTFC  (time to first chunk) :  指的是语音模型里流式 TTS 里的首包延迟，即从发请求到客户端收到第一段音频的时间

### 2.1 为什么 TTS 不直接用 TTFT

TTS 的 LLM 生成的是 speech token（语音 token），它不能直接播放，必须攒够一批之后经过 Flow DiT 变成 mel 频谱，再经过 HiFT 变成波形，才算一段能听的音频。这一段音频就叫 chunk。所以 TTS 关心的是第一个 chunk 什么时候到，而不是第一个 token 什么时候出来。

#### 2.2.1 Fun-CosyVoice3 里第一个 chunk 要等什么

#### 2.2.2 TTFC 由哪几段时间组成

- 入口：网络传输、HTTP 和 API 解析、构造请求、派发给第一个 stage。
- 输入处理：
    - 预处理：音频解码、重采样、图像处理、分词等，一般在 CPU 上。
    - 编码器：音频或视觉编码器，把原始输入变成模型能用的特征。
- 文本模型（thinker）产出首批文本：排队、prefill，再 decode 出第一批文本 token。很多语音模型要攒够若干个 token 才开始转发给下一级，所以这一段往往比纯文本的 TTFT 更长一些。
- 语音 token 模型（talker）产出首批 codec 帧：排队、prefill，再 decode 出足够组成第一个音频块的帧数。
- 声码器（vocoder / code2wav）产出首段波形：先攒够第一个块需要的帧（有些声码器还要额外的前后文帧），可能还要等凑 batch，然后解码成波形。
- 出口：编码成流式响应（PCM 或 SSE），经网络发回客户端。

## 3. 吞吐是什么

吞吐（throughput）是单位时间内系统完成了多少工作。单位有两种：

- tok/s：每秒生成多少个 token。cookbook 里"只测 LLM"的那张表用的是这个，比如 batch 16 时 4,260 → 6,388 tok/s。
    - 单请求时，吞吐就是由 TTFT 和 TPOT 决定的：一个用户每秒收到多少 token，约等于 1 ÷ TPOT。
    - 系统吞吐：整台机器每秒生成多少 token，是所有用户加起来的总数。
- req/s：每秒完成多少个请求。比如 c16 时 18.02 → 21.08 req/s。

## 4. 两者的关系

可以用排队来想象。假设服务器同时处理 N 个请求，每个请求平均耗时 L 秒，那么：

```
吞吐 ≈ N ÷ L
```

所以提高吞吐有两种办法：

1. 让每个请求更快（L 变小）：吞吐上升，延迟也下降，两全其美。
2. 同时处理更多请求（N 变大）：吞吐上升，但每个请求可能等得更久。

## 5. Benchmark Result Analysis

### 现象1: 请求速率request rate上升，但ITL变差，有以下几个可能原因：

| **原因** | **ITL 的表现** | **怎么验证** |
| --- | --- | --- |
| batch 变大，每一步本来就更慢 | 随负载平滑上升，中位数和 P99 一起涨 | 日志里 `#running-req` 变大，ITL 跟着慢慢涨 |
| CUDA graph 用不了 | 在某个负载点突然跳一截 | 日志里 `cuda graph: False`，同时 `#running-req` 超过 `--cuda-graph-max-bs`
把  `--cuda-graph-max-bs` 调大后重跑同样的负载。如果 ITL 的突变消失或往后推，就基本证实了这个假设 |
| prefill 插进来打断 decode | 中位数还行，P99 很高（偶尔卡一下） | 日志里 `Prefill batch` 很频繁，`#new-token` 很大 |
| KV cache 满了，触发 retraction | 出现卡顿，被踢的请求还要重新 prefill | 日志里有 `KV cache pool is full. Retract requests.`，`token usage` 接近 1.0 |
| 上下文越来越长 | 跟 batch 变大类似，平滑上升 | 输入或输出很长时，attention 读 KV cache 的量变大 |

前两种的区别在于形状：batch 变大是"一条斜坡"，CUDA graph 失效是"一个台阶"。

### 现象 2：request rate 上升，TTFT 变差

- 请求在排队：rate 超过了服务器的处理能力，请求进不来。表现是日志里 `#queue-req` 持续增长，不回落。
- KV cache 满了：没有空间接新请求，只能等别人生成完。表现是 `token usage` 接近 1.0，同时 `#queue-req` 在增长。
- `--max-running-requests` 到顶了：KV cache 还有空间，但正在跑的请求数已经到上限。表现是 `#running-req` 一直卡在同一个数上。
- prefill 本身变慢：输入很长，或者一次 prefill 要处理的 token 很多。长输入还会被 chunked prefill 切成好几段，分多步做完。可以看 `#new-token` 的大小。
- prefix cache 命中率低：本可以复用的 KV 没复用上，要重新算。可以看 `#cached-token` 是否接近 0。

### 现象 3：request rate 上升，throughput 不再上升

说明服务器已经饱和，这时可以看是哪种资源先到顶：

- `token usage` 接近 1.0：卡在 KV cache 显存；
- `#running-req` 卡在一个固定值：卡在 `--max-running-requests`；
- 两者都没满，但 `gen throughput` 不涨：卡在 GPU 算力或带宽上。

这时 `#queue-req` 会持续增长，TTFT 会大幅变差。

### 现象 4：ITL 的 P99 远高于中位数

说明大部分时候正常，偶尔会卡顿。常见原因：

- prefill 插进来打断 decode（最常见）；
- retraction 之后重新 prefill；
- CPU 端偶尔卡住，比如 Python 垃圾回收（GC）、调度器开销等。

### 现象 5：负载很低，ITL 也很差

这时问题跟负载无关：

- CUDA graph 被关掉了（启动参数里有 `--disable-cuda-graph`），日志会一直显示 `cuda graph: False`；
- 多卡张量并行（TP）的通信开销大；
- 模型太大，每一步读权重就要花很多时间（小 batch 时 decode 主要卡在显存带宽）。

### 现象 6：throughput 很低，但服务器明显没跑满

瓶颈不在 GPU 上：

- 客户端发得不够快：rate 设得太低，或者 `--max-concurrency` 卡住了；
- `#running-req` 一直很小，`#queue-req` 是 0：说明请求根本没送到，不是服务器处理不过来。

## 6. Benchmark 标准流程

- 写实验计划：要测什么、对比哪些方案、预期结果是什么
- 准备环境：下载模型、准备脚本、挂载存储
- 冒烟测试：用最小规模跑通整个流程
    - 目的：确认服务能启动、脚本没错、结果能成功保存、数字大致合理
    - 规模：少量请求、1–2 个负载点，几分钟内跑完
    - 什么时候做：新脚本、换了模型/硬件/参数/版本的时候；完全相同的配置重跑时可以跳过
- 精度验证：确认模型输出质量没有下降（量化方案尤其要做）
- 正式测试：扫描完整的负载范围，记录 TTFT、ITL、吞吐等指标
- 分析原因：对意外的结果做 profiling 和对照实验
- 写报告：给出结论、数据图、原因分析和下一步建议

## 7. Microbenchmark

benchmark时，有时会用到microbenchmark（微基准测试），就是单独把一个函数拿出来，用假输入反复跑，测它的耗时。microbenchmark 的好处。 跑一次只要几秒，不用启动整个 server、不用加载模型，噪声也小，适合快速试各种改法。

## 8. Interview Question

**LLM Serving Throughput vs Latency Analysis**

**System Setup**

- Model：Llama-style 8B BF16
- GPU：1 × H100 80GB
- Inference Engine：vLLM
- Input Length：1,024 tokens
- Output Length：256 tokens
- Traffic：固定并发数、Closed-loop Benchmark

**Benchmark Results**

| Concurrency | Output tok/s | Avg TTFT | Avg TPOT | GPU Util |
| --- | --- | --- | --- | --- |
| 1 | 120 | 40 ms | 8 ms | 35% |
| 4 | 420 | 55 ms | 9 ms | 58% |
| 8 | 760 | 75 ms | 10 ms | 78% |
| 16 | 1,150 | 130 ms | 13 ms | 91% |
| 32 | 1,300 | 350 ms | 24 ms | 96% |
| 64 | 1,320 | 900 ms | 48 ms | 98% |

围绕这些数据，回答：

> **Concurrency 指的是一条或者多条 Request 吗？**
> 

Concurrency指的是同一时间处于处理中，尚未完成的request数量，c=32，不代表GPU每轮Forward都会处理32个请求，可能有request在waiting queue里

> 为什么 Concurrency 从 1 增加到 16，Throughput 大幅增长？
> 

原因是GPU可以把多个请求组成Batch，复用模型权重，增加有效矩阵计算规模，提高GPU的资源利用效率

> 为什么 Concurrency 从 32 增加到 64，Throughput 几乎不再增长？
> 

情况A：GPU compute已经接近饱和，compute bound

情况B：GPU每秒读取的模型权重和kv cache已经接近带宽上限

情况C：KV Cache容量不足，假设KV Cache Pool最多只能容纳32个当前长度的request，虽然c翻倍，但实际的Batch Size并没有增加

情况D：Scheduler本身限制了Batch Size，内部有设置的参数限制了最大batch size

> 为什么 GPU Utilization 达到 98%，仍不能直接判断是 Compute-bound？
> 

> 如果要求 P99 TTFT 小于 500 ms，能不能根据这张表直接选择 Concurrency = 16？为什么？
> 

> 如果你是 vLLM Engineer，下一步会收集哪些指标来定位瓶颈？
> 

> 如何区分 Prefill Bottleneck、Decode Bottleneck、Scheduler Bottleneck？
> 

> 如果引入 Chunked Prefill，你会预期哪些指标发生变化？如何验证？
> 

> 为什么不能仅凭这一组 Benchmark 断言 vLLM 已经达到最大性能？
>
