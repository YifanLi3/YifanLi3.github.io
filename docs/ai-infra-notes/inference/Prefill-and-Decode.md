# 第 1 章 Prefill and Decode
## **1. 什么是 prefill？**

当你输入一个 prompt，比如 “What is the capital of California:”，模型需要先处理这些输入，叫做 **prefill**。在这阶段，模型会：

- 编码所有输入 tokens；
- 计算每个 token 的注意力结构；
- 把结果缓存到 KV Cache 中，供后续生成阶段使用。

### **1.1 为什么 prefill 效率高？**

因为 prompt 是一次性输入的，所以可以**高度并行**处理（比如用 GPU 同时处理 512 个 token）；相比之下，**生成阶段只能串行**，每次生成一个 token（因为下一个 token 依赖上一个）；

### 1.2 What does prefill do?

**预填充阶段。**在这个阶段中，我们**把整段prompt喂给模型做forward计算**。如果**采用KV cache技术，在这个阶段中我们会把prompt过Wk, Wv后得到的Xk, Xv保存在cache_k和cache_v中**。这样在对后面的token计算attention时，我们就不需要对前面的token重复计算**Xk, Xv**了，可以帮助我们节省推理时间。

Prefill 阶段是对当前调度到的 Prompt（可以是单个请求，也可以是多个请求打包成的 batch）进行**一次完整的前向传播**。模型会**并行处理**所有输入 token，**构建并写入初始 KV Cache**，同时得到第一个 token 的 logits。

```python
Input: "What is AI?" → tokenized → [1, 1724, 338, 319, 29973]  (5 tokens)

prefill(input_ids):
  1. Run all 5 tokens through the model in ONE forward pass
  2. For every transformer layer, attention computes K and V for all 5 tokens
  3. Those K/V tensors get written into the KV cache (via paged_cache.update())
  4. The model produces logits for the NEXT token (position 6)
  5. Sample from those logits → first generated token
```

## 2. **什么是** decode?

Each step: **feed in 1 token → get logits → sample → feed that sampled token back in next step**. This is the classic autoregressive generation loop, and it's exactly why the KV cache exists — without it, every decode step would need to recompute K/V for *all* previous tokens from scratch instead of just reading them from cache.

### 2.1 decode阶段，每一层得到的是什么？

层与层之间传的不是概率分布，而是 hidden state。它是一个长度为 `d_model` 的向量（比如 4096 维），也常被叫作「残差流」。

decode 一步的完整流程（每个请求只有 1 个新 token）：

第 0 步：Embedding 上一步采样出的 token id 去查 embedding 表，得到向量 `h`（4096 维）。

每一层（重复 N 次，比如 32 层）：

1. RMSNorm：对 `h` 做归一化，得到 `x`。
2. QKV 投影：从 HBM 读出本层的 `Wq`、`Wk`、`Wv`，计算 `q = x·Wq`、`k = x·Wk`、`v = x·Wv`。
3. RoPE：给 `q` 和 `k` 加上位置编码。
4. 写 KV cache：把这个新 token 的 `k`、`v` 存进 本层 的 KV cache（在 HBM 里）。
5. Attention：从 HBM 读出本层所有历史 token 的 K、V。
    - `scores = softmax(q·Kᵀ / √d)`：这是 attention 内部的那个 softmax。
    - `attn = scores · V`：按权重把历史信息加权求和。
    - 以上按多个 head 并行计算。
6. 输出投影 + 残差：读 `Wo`，计算 `h = h + attn·Wo`。
7. RMSNorm + MLP：读 `W_gate`、`W_up`、`W_down`，计算 `h = h + down(SiLU(gate(x)) * up(x))`。MLP 的权重最大，通常占整层权重的 2/3 左右。
8. 得到新的 `h`（还是 4096 维），交给下一层。

### 2.2 decode阶段，attention计算的维度
假设 Decode 阶段，单个 Attention Head：
- 当前只有一个 Query Token。
- 历史上下文有 4096 个 Token（这里指参与 Attention 的总长度）。
- Head Dimension = 128。

| Tensor | Shape |
| --- | --- |
| Q | (1, 128) |
| K | (4096, 128) |
| V | (4096, 128) |
| \(S=QK^T/\sqrt{128}\) | (1, 4096) |
| \(P=Softmax(S)\) | (1, 4096) |
| \(O=PV\) | (1, 128) |

同一组 Attention 权重会应用到 V 的所有维度上。V 的 head 的每个维度做了加权求和