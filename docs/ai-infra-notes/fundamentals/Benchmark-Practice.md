# **第 3 章 Benchmark 实践**

## 需求

> 我们是做代码助手的。想部署 Qwen3-30B-A3B。
> 
> - 负载特点：每个请求带大约 4k token 的仓库上下文（同一个项目的用户共享这部分上下文），加上大约 1k token 的用户问题，输出大约 300 token。
> - SLO（服务质量要求）：P90 首 token 延迟（TTFT）< 2 秒，中位数 token 间延迟（ITL）< 50ms（也就是每个用户至少 20 token/s）。
> - 质量：不能明显变差。
> - 问题：满足上面这些要求时，哪个方案每百万 token 最便宜？我们峰值大约 60 个并发用户，需要几张卡？

## **两个候选方案**

|  | **方案 A** | **方案 B** |
| --- | --- | --- |
| 模型 | `Qwen/Qwen3-30B-A3B-FP8`（FP8 量化） | `Qwen/Qwen3-30B-A3B`（BF16 原版） |
| 硬件 | 1×H100，一个副本 | 2×H100，TP=2 |
| 优点 | 便宜，单卡就能放下 | 精度无损，单个请求延迟可能更低 |
| 风险 | 量化可能掉精度；单卡上 KV cache 空间更紧 | 贵一倍，TP 有通信开销 |

核心问题： 同样花 2 张卡的钱，是"2 个方案 A 的副本"划算，还是"1 个方案 B 的实例"划算？

## 工作步骤

### 第 0 步：先写实验计划（真实工作里这一步不能省）

在跑任何东西之前，先写下你的假设，比如："我预计方案 A 的每卡吞吐更高，因为 FP8 让权重和计算量都减半；方案 B 在低负载时 ITL 更低。"跑完再回头对照，看哪些猜对了、哪些猜错了，为什么。

### 第 1 步：创建两个云端的空硬盘，`hf-cache` 用来缓存模型，`bench-results` 用来存结果。

```bash
modal volume create hf-cache
modal volume create bench-results
```

### 第 2 步：进入缓存模型的云端容器

```python
# modal shell：在 Modal 云端开一个容器，并把你的终端接进去
# --image lmsysorg/sglang:latest：容器使用 SGLang 官方镜像，里面已经装好了 SGLang 和 huggingface-cli
# --volume hf-cache：把你创建的 hf-cache 云端硬盘挂到容器里的 /mnt/hf-cache
modal shell --image lmsysorg/sglang:latest --volume hf-cache
```

### 第 3 步：下载两个30B的模型，下载完退出

```python
# 告诉 Hugging Face 把模型下载到 /mnt/hf-cache 这个目录。
export HF_HOME=/mnt/hf-cache

# 下载模型 放在/mnt/hf-cache/hub/models--Qwen--Qwen3-30B-A3B-FP8/
hf download Qwen/Qwen3-30B-A3B-FP8
hf download Qwen/Qwen3-30B-A3B
exit
```

### 第 4 步：开一台带 H100 的云端机器，把模型、结果硬盘和测试脚本都准备好

```python
cd ~/SGLang/codemate-bench
modal shell --gpu H100 --image lmsysorg/sglang:latest \
  --volume hf-cache --volume bench-results --add-local run_plan.sh
```

### 第 5 步：进入H100环境，做环境检查和冒烟测试

```bash
nvidia-smi
bash /mnt/run_plan.sh A quick
```

整个过程大约 10 分钟，你会依次看到这些阶段：

1. 打印 GPU 型号、SGLang 版本和本次配置
2. `Waiting for server...`：服务在启动，加载模型和捕获 CUDA graph 大约需要 1–3 分钟
3. `Server ready.`
4. GSM8K 精度测试，跑 50 道题，最后打印 `Accuracy: 0.xx`
5. 两轮 benchmark（请求速率 1 和 4），每轮最后会打印一个结果表格
6. `Done. Results in /mnt/bench-results/...`

grep -i "capture" /mnt/bench-results/plan_A_quick_***/server.log

> 加载模型和捕获 CUDA graph这一般是连续发生的吗？
> 

基本上是先后发生的，但中间还夹着一步：**分配 KV cache**。SGLang 启动时大致按这个顺序：

| **顺序** | **步骤** | **做什么** |
| --- | --- | --- |
| 1 | 初始化 | 设置 GPU，多卡时还要建立卡之间的通信（TP=2 时会用到） |
| 2 | **加载模型权重** | 把约 30GB 的权重从硬盘读进显存 |
| 3 | **分配 KV cache 池** | 算出剩下多少显存，按 `--mem-fraction-static` 的比例划一大块出来，专门存 KV cache |
| 4 | **捕获 CUDA graph** | 对一系列 batch 大小（1、2、4、8……）各跑一次 decode，把 GPU 操作"录制"下来 |
| 5 | 启动 HTTP 服务 | 开始监听端口，这时 `/health` 才会返回成功 |
| 6 | 预热请求 | 自己发一个小请求，确认一切正常 |

**为什么必须是这个顺序？**

- **先加载权重，再分配 KV cache**：只有权重放进去之后，才知道还剩多少显存可以给 KV cache。
- **先分配 KV cache，再捕获 CUDA graph**：CUDA graph 录制的是"在哪些显存地址上做什么计算"。录制完之后，每次回放都会访问完全相同的地址。所以权重和 KV cache 必须先在显存里固定下来，录下的地址才有效。如果之后再挪动内存，回放时就会读错位置。

> 会自己warmup吗，捕获cuda graph的batch是哪里设定的
> 

会，但只是很轻的预热。 sglang服务启动完成后，默认会自己发一个很小的请求，确认整个流程能走通。压测工具自己还有一套预热：脚本里的 `--warmup-requests 10` 会在正式计时之前先发 10 个请求，把一些第一次运行时才会触发的开销消化掉，比如某些 kernel 的 JIT 编译、内存池的首次分配。之后才开始计时。

所以一共有三层"预热"：

| **层次** | **谁做** | **目的** |
| --- | --- | --- |
| 捕获 CUDA graph | 服务启动时 | 预先录制 decode 计算，顺带把用到的 kernel 都跑了一遍 |
| 服务预热请求 | 服务启动后自动发 | 确认整个流程能走通 |
| `--warmup-requests` | 压测工具 | 正式计时前先跑几个请求，避免首次开销混进测量结果 |

sglang代码设定了捕获 1、2、4、8、12，然后 16 到 256 每隔 8 个取一个，再往上间隔越来越大，一直到 `max_bs`

`max_bs` 的默认值会根据 GPU 显存大小和 TP 数自动决定。如果实际 batch 超过了 `max_bs`，就不用 CUDA graph 了，改为普通方式执行，速度会慢一些。

### 第 6 步：跑全量测试

```bash
bash /tmp/run_plan.sh A
```

完整结果：

| **发送速率 (req/s)** | **实际完成 (req/s)** | **输出吞吐 (tok/s)** | Concurrency | **P90 TTFT (ms)** | **中位数 ITL (ms)** | **中位数 TPOT (ms)** | **SLO** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.99 | 297 | 1.6 | 69 | 4.7 | 5.1 | ✅ |
| 2 | 1.97 | 592 | 4.1 | 74 | 6.3 | 6.7 | ✅ |
| 4 | 3.89 | 1168 | 12.1 | 90 | 8.8 | 10.1 | ✅ |
| 8 | 7.51 | 2252 | 42.5 | 109 | 14.9 | 19.6 | ✅ |
| **12** | 10.67 | 3200 | 118.7 | **159** | 27.2 | **39.6** | ✅ |
| **16** | 12.15 | 3644 | 209.5 | **3447** | 39.1 | **56.6** | ❌ |
| 24 | 12.79 | 3838 | 280.4 | 13923 | 38.6 | 56.3 | ❌ |
| 32 | 13.23 | 3968 | 313.3 | 18814 | 37.8 | 52.8 | ❌ |

> 平均并发Concurrency怎么算的？
> 

平均并发就是平均来说，同一时刻有多少个请求正在被处理（已经发出、还没收到完整回复）

Concurrency = Successful requests x Mean E2E Latency / Benchmark duration

> Concurrency 和 Request throughput 有什么区别？
> 

|  | **Concurrency（并发）** | **Request throughput（请求吞吐）** |
| --- | --- | --- |
| 含义 | **某一时刻**有多少个请求正在处理中（在做queue，prefill和decode的requests数）。Concurrency = Request throughput × Mean E2E latency | **每秒**完成多少个请求。Successful requests ÷ Benchmark duration，Benchmark duration（总时长）是从发出第一个请求开始，到最后一个请求完成为止。 |
| 单位 | 个 | 个/秒 |
| 类比 | 餐厅里此刻有多少桌客人在吃饭 | 餐厅每小时能送走多少桌客人 |

> 什么是端到端延迟？
> 

端到端延迟（E2E Latency）是从客户端发出请求，到收到最后一个 token 为止的总时间，也就是用户从按下回车到看到完整回答所等的时间。

E2E 延迟 ≈ TTFT + ITL × (输出长度−1)

```bash
发出请求 → [排队] → [prefill：处理输入] → 第 1 个 token → [decode：逐个生成] → 第 300 个 token
|←──────────── TTFT ────────────→|←─────── 299 × TPOT ───────→|
|←─────────────────────── 端到端延迟 ─────────────────────────→|
```

> KV cache 的大小是怎么设定的？
> 

SGLang根据 mem_fraction_static: 0.83这个设定，意思是 GPU 显存的 83% 用来存放"静态"数据（模型权重加 KV cache），根据GPU型号

短请求，算力密集，可以适当调小

长请求，高并发，可以适当调大

> “为什么不把每个 batch 大小都录一遍？ 每录一个 graph 都要花时间、占显存。所以小 batch 录得密，大 batch 录得疏。实际运行时，如果当前 batch 是 13 个请求，就会补齐（padding）到 16，用 16 的那个 graph 来跑，多出来的 3 个位置是空算。这是用一点计算浪费换启动速度和显存。”
每个batch录的cuda graph为什么不一样？
> 

CUDA graph 是什么？ 平时 GPU 跑一步 decode，CPU 要一个接一个地发几百个 kernel（矩阵乘、attention、layernorm……）。每发一个都有 CPU 开销。小 batch 时，GPU 算得很快，大部分时间反而在等 CPU 发命令。CUDA graph 的做法是：先完整跑一遍，把这一串 kernel 调用"录"下来；以后直接让 GPU 整段重放，CPU 只发一次命令。

为什么和 batch 大小有关？ 录下来的不是 Python 代码，而是写死了的 kernel 调用。每个 kernel 处理多大的张量、读写哪块显存地址，全都固定了。

举个例子：

- batch=8 时，矩阵乘的输入是 `[8, 4096]`，录下来的 kernel 就只会处理 8 行。
- batch=16 时，输入是 `[16, 4096]`，kernel 的网格大小、甚至选用的 kernel 实现都可能不同。

> “这和你的实验有关系。 后面全量测试时请求速率会上到 16 req/s，并发量可能超过默认的 max_bs。如果你看到高负载下 ITL 突然变差，"batch 超过了 CUDA graph 的范围，退回普通执行"就是一个可以验证的假设。这正是之前说的第 4 步：深挖原因。”
这个意思是说因为batch太大，没发使用cuda graph了是吗
> 

有这个形状的 graph 就重放，没有就走普通执行（eager mode）。录过的最大 batch 叫 `max_bs`（可以用 `--cuda-graph-max-bs` 设置）。当前 batch 超过 `max_bs` 时，没有更大的 graph 可以 padding 过去，只能退回 eager 模式，每一步重新由 CPU 逐个发 kernel

> CUDA graph 主要是为了省 CPU 开销吗？
> 

准确地说，省的是 CPU 一个一个发 kernel 的开销：Python 代码本身的执行、调用 CUDA 接口、每次 kernel 启动的延迟。

decode 每一步只处理每个请求的 1 个 token，GPU 算得很快，CPU 发命令反而成了瓶颈，所以 CUDA graph 在 decode 阶段收益最大。prefill 一次处理很多 token，GPU 本身就很忙，CPU 开销占比小，这个问题就没那么突出。

### 第 7 步：分析算成本

### 第 8 步：深挖为什么

### 第 9 步：写报告