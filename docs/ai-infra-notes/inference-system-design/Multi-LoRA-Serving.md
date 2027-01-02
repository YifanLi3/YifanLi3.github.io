# 第 1 章 Design a multi-LoRA LLM inference serving system
## 假设有这么一个场景：

Design a multi-tenant LLM inference serving system that efficiently serves thousands of LoRA adapters sharing the same base model, while maintaining high throughput and low latency.
- 一个 Llama 8B Base Model。
- 10,000 个客户，每个拥有独立的 LoRA adapter。
- 每个 request 可以指定使用哪个 adapter。
- GPU 显存有限，无法同时加载所有 adapter。
- 系统需要支持 concurrent requests、continuous batching、dynamic adapter loading。
- 尽可能降低 TTFT、TPOT 和 GPU 成本。

## 设计
### 第一步，Clarify Requirements，明确需求
先问：我们需要支持多少个 adapter？是不是所有 adapter 都共享同一个 base model？每秒有多少 requests？客户是否可以动态上传新的 adapter？我们的主要目标是降低 latency，还是提高 throughput 和 GPU utilization？

这里我们就假设我们有一万个客户，每个客户都基于同一个 Llama 8B 模型训练了自己的 LoRA adapter。客户可以上传 adapter，并且在发送 inference request 时指定 adapter ID。我们的目标是在保证 TTFT 和 TPOT 的同时，尽可能减少 GPU 成本。

### 第二步，Capacity Estimation，容量估算

假设我们有四张 H100，每张有 80 GB HBM。每张 GPU 上部署一个独立的 vLLM instance。

8B 模型使用 BF16，大约需要 16 GB 显存。假设每个 LoRA adapter 是 50 MB，一万个 adapter 就需要 500 GB 存储。所以即使我们有四张 H100，也不可能把所有 adapter 都放进显存，而且我们还需要给 KV Cache 预留大量空间。所以我们需要分层存储和动态加载。

因此，我会把 adapter 的存储分成三层：Object Storage、CPU Memory 和 GPU HBM。Object Storage 保存全部 adapter，CPU Memory 缓存比较常用的 adapter，HBM 缓存最热门和当前正在使用的 adapter。

### 第三步，High-Level Architecture

![Multi-LoRA Serving 整体架构：API Gateway → LoRA-Aware Router → Inference Replicas → CPU Adapter Cache → Object Storage](/images/multi-lora-architecture.png)

从上往下设计整个系统。首先是 API Gateway，然后是 Global Router，下面连接多个 vLLM instance。

每个 instance 内部包含 Scheduler、Adapter Manager、KV Cache Manager 和 Model Executor。外部还有 Object Storage，用来持久化存储所有 adapter。

所以假设在四个 vLLM instance 上面设计一个 Global Router。这个 Router 需要知道每个 instance 当前缓存了哪些 adapter，以及它们的负载情况。

### 第四步，Request Lifecycle

假设现在有三个请求进来了，Request 1 使用 Adapter A，Request 2 使用 Adapter B，Request 3 也使用 Adapter A。

GPU 1 已经缓存了 Adapter A，GPU 2 缓存了 Adapter B，而 GPU 3 和 GPU 4 都比较空闲。

最简单的情况下，我会把 Request 1 和 Request 3 发给 GPU 1，把 Request 2 发给 GPU 2。这样三个请求都不需要额外加载权重。

但是，如果 GPU 1 已经非常繁忙，预计要排队 200 毫秒，而 GPU 3 加载 Adapter A 只需要 10 毫秒，并且马上就能执行，那么我会选择 GPU 3。

我的 routing policy 不会单纯追求 cache hit rate，而是会综合考虑预计排队时间、adapter loading latency 和计算时间。

现在我们跟着 Request 3 走。它被发送到了 GPU 3 对应的 vLLM instance。

Request 进入 vLLM 的等待队列，同时触发 Adapter Manager 检查 Adapter A 是否已经在 HBM 中。发现没有，但是 CPU Memory 里面有，于是发起异步的 CPU-to-GPU memory copy。

在这 10 毫秒里面，Scheduler 不会停止工作，而是继续调度其他已经 ready 的请求。

等 Adapter A 加载完成，Scheduler 在下一轮调度时，就可以把 Request 3 加入 batch，开始 prefill。

假设这个时候 GPU 3 上还有另外两个正在 decode 的请求，分别使用 Adapter B 和 Adapter C。

那么现在就出现了这道题最核心的技术问题：三个请求使用不同的 adapter，怎么在同一次 model forward 中进行计算？

我的设计是把 Base Model 的计算和 LoRA 的计算分开。

因为三个请求的 Base Model 权重完全一样，所以它们仍然可以组成一个 batch，执行共享的矩阵乘法。然后根据每个 token 所属的 adapter，分别计算对应的 LoRA 增量，再把增量加回 Base Model 的计算结果。

为了避免每个 adapter 单独启动大量 GPU kernel，我会考虑使用 grouped GEMM 或专门的 Multi-LoRA kernel，把不同 adapter 的低秩矩阵运算组织在一起。

在 prefill 阶段生成的 KV Cache，我会按照 adapter ID 和版本进行隔离。因为即使两个请求的 prompt 完全一样，不同 adapter 也可能产生不同的 K 和 V。

接下来，Request 3 进入 decode 阶段。在整个生成过程中，我会通过 reference counting 保证 Adapter A 不被淘汰。

等 Request 3 生成结束，reference count 减一。如果没有其他请求使用 Adapter A，我也不会立即删除它，而是让它继续留在 HBM 里面。

### 第五步，Scalability and Reliability

如果某个 adapter 突然变得特别热门，如何复制到多个 instance？如果 GPU 显存不足怎么办？如果 adapter 加载失败怎么办？如何通过 autoscaling 应对流量增长？如何监控 TTFT、TPOT、P99 latency、adapter cache hit rate 和 GPU utilization？

这个例子里，如果之后有新的 adapter 需要加载，但 HBM 空间不足，我就使用 LRU 策略，从当前没有被活跃请求引用的 adapter 中，淘汰最久没有使用的一个。

最后，如果我发现 Adapter A 的请求量突然增长，占到了整个系统流量的 50%，我就会主动把 Adapter A 复制到更多 vLLM instances 上，而不是让所有请求都集中到 GPU 1。

我还会监控 adapter cache hit rate、adapter loading latency、request queue time、TTFT、TPOT 和 GPU utilization，通过这些指标判断瓶颈究竟是在权重加载、请求调度，还是 GPU 计算。

### 第六步，Technical Deep Dive

回忆刚才的设计，你需要深入讲几个问题：

Adapter Manager：三级存储、异步加载、LRU eviction、reference counting。
>
>
Global Router：如何平衡 adapter cache hit rate 和 GPU load balancing。
>
>
Scheduler：如何处理 adapter 尚未加载的请求，以及避免 starvation。
>
>
Multi-LoRA Kernel：不同 adapter 的 requests 如何在同一个 batch 里面计算。
>
>
KV Cache：为什么不同 adapter 的 prefix cache 需要隔离。
>
>

怎么设计multi LoRA scheduler，平衡延迟，吞吐和公平？
> 假设一个vLLM instance跑在一张gpu上，每轮有512个token的预算，现在有100个正在decode的请求，每个prompt是1000token；
先假设adapter都ready，KV空间也足够。第一反应可以是decode优先，这一轮100个token生成；剩下412个给某个新请求做chunked prefill，这样正在输出的客户不会被卡住。
但如果decode涨到500个，新请求ttft就会变差。反过来，prefill优先能更快启动却可能导致decode停顿，TPOT变差。
这就是核心取舍，我选择用SLO aware的动态调度，先约定目标，如果TPOT快超了，就优先decode，缩小prefill chunk，如果TTFT快超了，就多给prefill些预算。
>

假设同一张gpu来了20个请求，10个adapter，但平均2个request用一个adapter，怎么设计？
> 让20个组一个mixed batch，base部分20个token一起做矩阵乘，LoRA部分按ID分10组，用grouped GEMM或者multi LoRA kernel，把这些尽量一起计算
>

假设hbm快满了，一个冷门adapter请求刚进来，而热门adapter A还有很多请求在跑，你会淘汰谁，什么时候加载，以及怎么保证不把不在用的adapter踢掉？
>只要活跃的在用，reference count大于0，就不能淘汰，然后空闲的adapter可以LRU，也可以更进一步，考虑把重新加载成本，大小，预测热度等权重加上。
如果暂时没有空间，就排队，换个instance，或者拒绝。核心是保护已经在跑的服务。
>

## **Reference**

| 资料 | 学习重点 |
| --- | --- |
| Baseten: How to serve 10,000 fine-tuned LLMs from a single GPU | 最贴近这道题 |
| Baseten: Practical LoRA Research | Multi-tenant batching 和 kernel 实现 |
| Baseten: Multi-LoRA RL Inference at Scale | 更深入的分布式计算和性能优化 |
| vLLM LoRA Adapters | 实际 inference engine 如何支持 LoRA |

