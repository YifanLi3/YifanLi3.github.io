# 第 1 章 Model Runner
首先提出下面这几个问题，然后我们通过走一个例子，来理解一下vllm runtime是怎么做general model runner的。

Question：
- 不同长度的 requests 怎么组成一个 tensor？
- Prefill 和 Decode 为什么可以放在同一个 batch？
- Attention kernel 怎么知道哪些 token 属于同一个 request？
- 怎么知道历史 KV cache 存在哪里？
- 新生成的 K 和 V 应该写到哪个物理位置？
- 为什么不需要对每个 token 的 logits 都进行 sampling？
- Suppose the scheduler selects two decode requests and one chunked prefill request. How does the model runner prepare the input tensors, attention metadata, and KV-cache mappings, and execute them together in a single forward pass?

## 1. Example Setup
假设scheduler这一轮选中了三个requests：

| Request | Phase | 已计算并缓存的 token | 本轮计算 token |
| --- | --- | --- | --- |
| A | Decode | 100 | 1 |
| B | Decode | 200 | 1 |
| C | Chunked Prefill | 0 | 4 |

假设C的完整的prompt有10个token但这一轮只处理了前4个。为了方便计算，我们假设：
- Hidden size = 4096
- KV Cache Block Size = 16
- 本轮总共计算 6 个 token
- 使用标准 causal attention

### Q1. 不同长度的 requests 怎么组成一个 tensor？
答案是：Token Packing（将本轮需要计算的 token 拼接成一个 flattened tensor）。

传统 batching 可能需要 padding，将所有 request 补齐到相同长度。但 inference engine 可以把不同 requests 的 token 直接拼接起来。

![把不同 request 的 token 拼接成 Packed Input IDs，再经过 Embedding Layer 得到 [6, 4096]](/images/packed-input-ids.png)

注意：A 已经缓存的 100 个 token 和 B 已经缓存的 200 个 token，并不会重新放入 input_ids，因为它们的 K 和 V 已经存在 KV Cache 中。

所以这个问题的答案是：Instead of padding requests to the same sequence length, the model runner packs the scheduled tokens from different requests into a flattened input tensor. It also maintains metadata to preserve request boundaries and token positions. This allows the GPU to process tokens from multiple requests efficiently.

### Q2. Prefill 和 Decode 为什么可以放在同一个 batch？
因为 Prefill 和 Decode 本质上都在执行相同的 Transformer forward computation。
所以这个问题的答案是：Prefill and decode can be batched together because they share the same model weights and most of the same computation, such as QKV projections and MLP layers. The main difference is their attention pattern and query length. The runtime uses attention metadata and appropriate attention kernels to handle those differences.

### Q3. Attention kernel 怎么知道哪些 token 属于同一个 request？
通过 Attention Metadata，其中一个重要的数据结构叫 query_start_loc。

### Q4. 怎么知道历史 KV Cache 存在哪里？
通过 Block Table。
```python
block_table_A = [5, 2, 8, 12, 3, 9, 15]

block_table_B = [
    20, 23, 19, 25, 28, 21, 30,
    31, 26, 32, 34, 36, 40
]

block_table_C = [7]
```

![Request A 的 Logical Blocks 通过 Block Table 映射到 GPU KV Cache Pool 中的 Physical Blocks](/images/block-table.png)
所以这个问题的答案是：The KV cache manager maintains a block table for each request, mapping logical blocks to physical blocks in GPU memory. Given a token position, the attention kernel calculates the logical block index and the offset within the block, then uses the block table to locate the corresponding physical KV cache entry.

### Q5. 新生成的 K 和 V 应该写到哪个物理位置？

### Q6. 为什么不需要对每个 token 的 logits 都进行 sampling？
因为 Forward computation 和 Sampling 是两个不同的操作。

LLM 可以为每一个输入 token 计算用于预测下一个 token 的 hidden state，但在正常的文本生成过程中，并不是每一个位置都需要生成新的 token。

### Q7. 完整的 Model Runner
就是以上这几步的组合

### Q8. Request C 做 Prefill，为什么不能看到未来的 C0、C1、C2？
如果 I 在 Attention 时可以看到 love，那模型就已经看到了它需要预测的答案。可是 Inference Prefill 时，完整 Prompt 已经知道了呀？

![Attention scores: Q 和 K 两两点积得到 [4, 4] 矩阵](/images/attention-scores.png)

![Causal Mask: 未来 token 的 scores 被设为 −∞，Softmax 后权重为 0](/images/causal-mask.png)
```python
scores = Q @ K.T / math.sqrt(d)
scores = scores.masked_fill(causal_mask, float("-inf"))
weights = torch.softmax(scores, dim=-1)
output = weights @ V
```
实际 FlashAttention 会通过 tiling 和 online softmax 避免在 HBM 中显式存储完整的 Attention Scores 矩阵。所以 Prefill 能够并行执行的原因，就是一次矩阵乘法可以同时计算所有 Query 对应的 Attention Scores，而 Causal Mask 保证每个 Query 只能使用自己和之前的 token 的信息。