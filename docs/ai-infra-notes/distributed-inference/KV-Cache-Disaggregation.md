# 第 9 章 KV Cache Disaggregation
传统架构中，每个 inference instance 都有自己的 KV Cache。但假设用户第一次请求被分配到 GPU 0，产生了很长的 KV Cache。 第二次请求被分配到 GPU 1，但是 GPU 1 没有之前的 KV，可能需要重新 Prefill。KV Cache Disaggregation 可以将部分 Cache 独立管理。

```text
 GPU 0            GPU 1            GPU 2
┌────────┐       ┌────────┐       ┌────────┐
│ Model  │       │ Model  │       │ Model  │
│ Hot KV │       │ Hot KV │       │ Hot KV │
└───┬────┘       └───┬────┘       └───┬────┘
    │                │                │
    └────────────────┼────────────────┘
                     ↓
          Shared KV Cache Layer
          ┌──────────────────┐
          │ CPU DRAM         │
          │ Remote Memory    │
          │ Local SSD        │
          │ Remote Storage   │
          └──────────────────┘
```
这样不同的 inference workers 可以根据需要获取和复用 KV Cache。注意，通常仍会将当前 Attention 频繁使用的 KV 保留或加载到本地 GPU HBM，否则每生成一个 token 都跨网络读取大量 KV，会产生严重的通信开销。

主要解决的问题
- GPU HBM 容量有限。
- 跨 replica 复用 KV Cache。
- Multi-turn conversation。
- Agent 长上下文和重复前缀。
- 减少重复 Prefill。
- Compute 和 Storage 独立扩容。