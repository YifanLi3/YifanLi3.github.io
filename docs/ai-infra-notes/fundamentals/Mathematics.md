# 第 1 章 Mathematics
## 1. Arithmetic Intensity是什么，如何定义的？

**运算强度**定义就是："每读取 1 Byte 数据，能做多少次浮点运算"。它衡量的是：完成某个计算任务，需要执行多少 FLOPs，以及为了完成它，需要在指定存储层级搬运多少 Bytes。

Arithmetic intensity (AI) is FLOPs per byte moved from memory.
A kernel with low AI is memory-bound; high AI is compute-bound.

For a GEMM $Y = XW$ with $X \in \mathbb{R}^{M \times K}$,
$W \in \mathbb{R}^{K \times N}$ and $b$ bytes per element,
counting both operand reads and the result write,

$$
\mathrm{FLOPs} = 2MKN,
\qquad
\mathrm{bytes} = b(MK + KN + MN),
\qquad
\mathrm{AI} = \frac{2MKN}{b(MK + KN + MN)}.
$$


下面的例子是一次矩阵乘法（GEMM）的运算强度：

### **1.1 为什么 FLOPs = 2MKN**

输出矩阵 Y， 一个点积需要：

- K 次乘法
- K-1 次加法

合计约 2K 次浮点运算（1 次乘法 + 1 次加法 = 一个 "乘加"，通常算作 2 FLOPs）。

输出矩阵 Y 共有 M x N 个元素，所以总浮点运算数为：

M × N × 2K = 2MKN FLOPs

### **1.2 为什么 bytes = b(MK + KN + MN)**

要完成这次 GEMM，最少需要从内存中：

- **读取** X：M * K 个元素
- **读取** W：K * N 个元素
- **写回** Y：M * N 个元素

每个元素占 b 字节（比如 FP32 是 4 字节，FP16/BF16 是 2 字节），所以总的内存搬运量是：

bytes = b(MK + KN + MN) bytes = *b*(*MK* + *KN* + *MN*)

（这里假设的是理想情况——每个元素只读/写一次，没有考虑 cache 未命中重复读取等实际硬件因素，是一个"下限"估计。）

### 1.3 用 Arithmetic Intensity 解释为什么 Batching 有用

LLM Inference 中一个非常重要的优化：Batching

举个例子，情况A只计算一个 Token (数据格式是BF16 (2Bytes))：

X = [2, 3], W = [4, 5 / 6, 7], 

计算量 = 2 x 1 x 2 x 2 = 8 FLOPs，

bytes =  2 x 2bytes(读取X) + 4 x 2bytes(读取W) + 2 x 2 bytes(写入Y) = 16 bytes，

那么AI = 8 / 16 = 0.5 FLOPs/Byte

情况B两个token一起算：

X = [2,3/8,9], W = [4, 5 / 6, 7], 

那么AI = 16 / 24 = 0.66 FLOPs/Byte

计算量增加了一倍，但 Memory Traffic 只从 16 增加到 24 Bytes，因此 Arithmetic Intensity 提高了。

所以结论是，随着 Batch Size 增加：

- GPU 的计算量增加。
- 但是模型权重读取量不需要同比增加。
- 每读取一个 Byte，GPU 能做更多计算。

这也是为什么 **Continuous Batching 是 vLLM、SGLang 等推理框架非常重要的优化技术**。

## 2. 推理和训练一次的计算量

推理：2ND （主要统计模型参数参与的矩阵乘法）

其中：

- **2**：每个参数参与计算时，近似需要一次乘法和一次加法
- **N**：模型参数数量
- **D**：处理的 token 数量

每个token的浮点运算数是2N，在主要是矩阵乘法的运算里，加法次数与乘法次数大约相同，所以通常近似认为是1multiply + 1 ADD = 2 FLOPs

训练：每个 token 的训练计算量 = 前向2ND + 反向4ND ，则总计算量表示为6ND

## 3. 常用terms

Flops和FLOPS的区别，这是 AI Infra 面试中非常重要的区别。
|  | FLOPs | FLOPS |
| --- | --- | --- |
| 含义 | Floating Point Operations浮点运算次数 | 每秒浮点运算次数 |
| 衡量什么 | 计算任务有多大 | 硬件计算速度有多快 |
| 单位 | FLOPs | FLOPs/s |
| 举例 | 100 GFLOPs | 100 TFLOPS |

常用单位换算表

| 前缀 | 名称 | 10 的幂次 | 数值 |
| --- | --- | --- | --- |
| K | Kilo（千） | 10^3 | 1,000 |
| M | Mega（百万） | 10^6 | 1,000,000 |
| G | Giga（十亿） | \(10^9\) | 1,000,000,000 |
| T | Tera（万亿） | \(10^{12}\) | 1,000,000,000,000 |
| P | Peta（千万亿） | \(10^{15}\) | \(10^{15}\) |
| E | Exa（百亿亿） | \(10^{18}\) | \(10^{18}\) |


## 4. Roofline Model

![Roofline Model](/images/roofline-model.png)

计算性能 (FLOP/s) = AI (FLOP/Bytes) x bandwidth (Bytes/s)

>为什么斜线是 Memory-bound，横线是 Compute-bound？
>

Roofline 的斜线表示「数据供应能力限制计算速度」，横线表示「数据已经供应得足够快，但 GPU 计算单元本身达到极限」。斜线表示假设 GPU 有足够大的工作量、足够的并行度和理想的执行效率，那么这个区域的理论性能上限由 HBM Bandwidth 决定。

## **5. Cost per Token**

$$
\text{Cost per 1M tokens} =
\frac{\text{GPU cost per hour} \times 10^6}
     {\text{Output tokens/sec} \times 3600}
$$

所以更贵的 GPU 不一定意味着更贵的 inference。
## 6. Interview question

来看一道LLM Inference 性能估算面试题练练手，给定下面的model/gpu/request parameters：

Model — Qwen 3.8

| Parameter | Value |
| --- | --- |
| Parameters | 27B |
| Layers | 64：48 (linear) + 16 full attention |
| Query heads | 24 |
| KV heads | 4 |
| Head dimension | 256 |
| Assumed overhead | 5 GB |

GPU — H100

| Parameter | Value |
| --- | --- |
| GPU capacity | 80 GB |
| HBM bandwidth | 2 TB/s |
| Compute throughput | 200 TFLOP/s |

Request Shape：Batch size = 1 vs. Batch size = 16

**Question：Estimate for each decode-step, what would be the output token rate? And whether the decoding is memory-bound or compute-bound?**

### 4.1 第一步：首先需要去clarify的几个点

- 模型用的精度Precision是多少：假设用BF16 → 2 bytes
- Assumed overhead是多少：假设用5 GB
- Assumed context length是多少： 假设用8192

### 4.2 第二步：明确Output token rate怎么计算

Output token rate就是throughput，throughput怎么计算？1 / T

Memory time： Tmemory = Bytes Transferred / Memory bandwith

Compute time：Tcompute = FLOPs / GPU Compute Throughput

T = max（Tmemory ， Tcompute）

为什么取 Max？因为较慢的那个过程决定了理论上最早能完成的时间。

> 这道题里GPU Compute Throughput是题目给的，但是是怎么计算的？
> 

GPU 有大量计算单元，比如 CUDA Cores 和 Tensor Cores。GPU 理论算力主要取决于：

Peak FLOPs = 每周期可执行的FLOPs x GPU Clock Frequency

假设一个GPU有1000个计算单元，每个计算单元每个clock period可以完成2 FLOPs，GPU clock frequency为1 GHz，那么：

Compute throughput = 1000 x 2 x 10^9 = 2 x 10^12 = 2 TFLOP/s

这是粗略估计，实际做性能分析时，需要确认硬件规格以及使用的是哪种精度、是否启用 Tensor Cores、是否包含稀疏加速等。

### 4.3 第三步：计算Bytes Transferred 和 Tmemory

Bytes Transferred大概包括三部分：

- Model parameter：27B x 2 = 54GB
- KV cache
- Assumed Overhead：5 GB

主要的难点是计算KV cache所占的memory

KV cache = 2 x 2 x 16 x 4 x 256 x 8192 x B = 0.54B GB

### 4.4 第四步：计算FLOPs 和 Tcompute

做一次decode需要的计算包括matrix FLOPs和Attention FLOPs：

- matrix FLOPs上面讲过，简单的计算就是2N = 2 x 总参数量27B = 54 GFLOPs

### 4.5 第五步：判断Memory bound 还是Compute bound

第一个办法：如果Tmemory > Tcompute，就是Memory bound，反之就是compute bound

第二个办法：通过roofline model，critical AI是200 TFLOP/s / 2TB/s = 100 FLOPs/Byte，比较FLOPs/Bytes Transferred
这是粗略估计，实际做性能分析时，需要确认硬件规格以及使用的是哪种精度、是否启用 Tensor Cores、是否包含稀疏加速等。
