# 第 1 章 Prefill and Decode
## 1. What does prefill do?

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

Prefill does two things at once:

1. Writes KV cache for the 5 prompt tokens (for future reuse)
2. Produces the logits that get sampled into the first generated token (token 6)

## 2. What does decode do?

Each step: **feed in 1 token → get logits → sample → feed that sampled token back in next step**. This is the classic autoregressive generation loop, and it's exactly why the KV cache exists — without it, every decode step would need to recompute K/V for *all* previous tokens from scratch instead of just reading them from cache.

```python
decode_step(29915, cache)
   → input = [[29915]]              ← just 1 token, shape [1, 1]
   → model.forward(input, past_key_values=cache)
       → attention: Q from this 1 new token, K/V pulled from cache (all 6 previous tokens + this new one)
   → logits[:, -1, :] → sample() → token 7
   
```
