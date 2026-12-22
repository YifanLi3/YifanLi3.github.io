# **第 5 章** MoE

## 1. MoE做什么？

要计算的就是每个expert的FFN。

普通Transformer中，每个token都经过同一个FFN：

```
x → Linear → 激活函数 → Linear → y
```

MoE层中有很多个FFN，每个FFN叫一个expert。router会为每个token选择其中几个expert，例如`top_k=2`：

```
token 0 → expert 3、expert 7
token 1 → expert 7、expert 1
token 2 → expert 3、expert 5
```

每个expert都有自己的一套权重矩阵：

```
expert 1: W1_up, W1_down
expert 3: W3_up, W3_down
expert 7: W7_up, W7_down
```

所以`token 0`需要计算：

```
token0 × expert3权重
token0 × expert7权重
```

## 2. MoE是如何在gpu里计算的

最简单的写法是每个token单独计算：

```
token0 × W3
token2 × W3
token0 × W7
token1 × W7
```

每次都要从显存读取一次expert权重。一个expert矩阵可能有几十MB，但一次只算1个token，计算量很小，GPU大部分时间都在等数据读入。这就像为了运一个箱子，开一辆大卡车往返一次。

更好的方法是把选中同一个expert的token放在一起：

```
[token0, token2] × W3
[token0, token1] × W7
```

W3只需要读取一次，就可以同时计算多个token。GPU有几千个计算核心，适合批量做矩阵乘法：

```
[多个token的输入] × [一个expert权重]
```

## 3. 用Deepseek V3作为例子
### 3.1 整体数据流：
→ 配合DP，先把所有的weights load到所有的GPU上

→ attention算完得到 hidden_states

→ gate：算出每个 token 对 256 个专家的打分

→ topk：每个 token 选出 8 个专家和对应权重

→ dispatch：把 token 发到这些专家所在的 GPU（通信）

→ run_moe_core：每块 GPU 计算自己的专家（计算）

→ combine：把结果发回 token 原来的 GPU，按权重加起来（通信）

→ 再加上共享专家的输出

### 3.2 Router：gate 和 top-k
Gate 就是一个小线性层，权重形状是 [256, 7168]。它给每个 token 算出 256 个分数
```python
self.weight = nn.Parameter(
    torch.empty(
        (config.n_routed_experts, config.hidden_size),
```
这行代码是在给 MoE 的路由器（gate）创建一个权重矩阵。权重矩阵会和token的hidden state做一个线性变换然后softmax打分。路由器的工作是：对每个 token 打分，决定把它交给哪几个专家（expert）处理。

Top-k 根据这些分数选专家。DeepSeek-V3 用的是“分组选择”，代码在 biased_grouped_topk_impl。
- 把 256 个专家分成 8 组，每组 32 个
- 每组取分数最高的 2 个专家，把它们的分数加起来，作为这一组的组分
- 从 8 组里选出组分最高的 4 组
- 只在这 4 组、共 128 个专家里，选出分数最高的 8 个

### 3.3 专家怎么分布到 GPU 上：TP 还是 EP
#### 3.3.1 Standard dispatcher，所有 token 都复制一份，最后 all-reduce
sglang的实现是，batch里的每个token用DP分到不同gpu里做attention，然后每个token产生的hidden state通过all gather发往全部参与EP的gpu上，这样在所有参与EP的gpu里就有全部的hidden state矩阵，然后选中的expert就全部计算。不需要的hidden state也会被计算，但在all reduce的时候会被置为0，这样就不会被误加。

这个方式的优点是简单，适合单机 8 卡。缺点是每块 GPU 都要持有全部 token，扩展到很多块 GPU 时浪费很大。
#### 3.3.2 DeepEP dispatcher，用 all-to-all 真正发送 token
每块 GPU 只持有自己的那批 token（通常配合 DP attention 使用），然后把每个 token 精确地发到它要去的专家所在的 GPU。这就是 all-to-all 通信。

### 3.4 DeepEP 的两种模式
DeepEP Dispatcher 会根据当前 batch 是 prefill 还是 decode 自动选择模式

Normal 模式：用于 prefill，追求吞吐量
- 先跑 get_dispatch_layout 统计出实际要收的 token 数，再按这个数分配 buffer，大小随 batch 变

Low-latency 模式：用于 decode，追求低延迟
- 固定大小的缓冲区：基本多少个request就多少个新token，上限好预估
- 跨机器 RDMA，机器内经过 NVLink 转发：少了一跳，延迟更低。
- 形状固定（request数固定），所以可以用 CUDA Graph。

### 3.5 专家计算：grouped GEMM
每块 GPU 收到 token 以后，要对自己的 8 个专家分别做 MLP：gate_up 投影、SiLU 激活、down 投影。如果每个专家单独启动一个 GEMM kernel，就有很多次 kernel 启动，而且每个 GEMM 都很小，GPU 吃不饱。所以实际做法是：先把 token 按专家排好序，再用一个 grouped GEMM kernel 一次算完所有专家。

weights堆成了一个大矩阵，按专家编号，kernel按照偏移去切

kernel 写结果是渐进的，专家 1 的输出先落进显存，这时候另一个 stream 就能开始拷它，而 kernel 还在后面的专家上跑。

### 3.6 Combine
用 gate 的 top-k 权重。 就是 router 给每个选中专家打的那个分数，比如 top-2 就是两个专家的权重各乘自己的输出再相加。但topk不太一样，选的时候是原始256个分数，选前k个；combine 的时候把这 k 个分数重新归一化，让它们加起来等于 1

### 3.7 问题
为什么大规模部署时 MoE 用 EP 而不是 TP？ TP 会把每个专家切得很窄，GEMM 效率低；EP 让专家保持完整，代价是需要做 all-to-all 通信。

all-reduce 和 all-to-all 有什么区别？ all-reduce 是每块 GPU 的数据加起来，所有 GPU 拿到同样的结果。all-to-all 是每块 GPU 给每块 GPU 发不同的数据，类似“交换快递”。

DeepEP 的 normal 和 low-latency 模式有什么区别，为什么 decode 用后者？ 见上面第 4 节的表格。核心是 decode 阶段 batch 小、对延迟敏感，需要 CUDA Graph 和固定形状。

负载不均衡怎么办？ 某个热门专家收到很多 token，其他 GPU 只能干等。办法有：在训练时用 correction_bias 平衡负载；在推理时用 EPLB（Expert Parallel Load Balancer），把热门专家复制到多块 GPU 上（冗余专家）。

DeepSeek 为什么要先选组再选专家？ 为了限制每个 token 最多发往 4 台机器，减少跨机通信。