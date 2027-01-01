# 第 3 章 Paged Attention

## Reference

https://arxiv.org/abs/2309.06180

这一章从最朴素的 KV Cache 实现开始，每一版只解决上一版的一个问题，最后自然走到 Paged Attention。为了讲清楚，代码里只看一层。所有版本都用同一套接口：`append(seq_id, k, v)`、`get(seq_id)`、`free(seq_id)`，方便逐个对比到底改了哪里。

## 1. Baseline：用 list 存，取的时候拼起来

最符合直觉的写法：每个 sequence 一个 list，来一个 token 就往里 append 一个 K、V；做 attention 时再 `torch.cat` 成一个完整的张量。

```python
import torch


class KVCache:
    def __init__(self):
        self.cache = {}   # seq_id -> (list of K, list of V)

    def append(self, seq_id, k, v):   # k, v: [n, H, D]，decode 时 n = 1
        if seq_id not in self.cache:
            self.cache[seq_id] = ([], [])

        keys, values = self.cache[seq_id]
        keys.append(k)
        values.append(v)

    def get(self, seq_id):
        keys, values = self.cache[seq_id]
        return torch.cat(keys, dim=0), torch.cat(values, dim=0)   # 每次都把全部历史复制成一个新张量

    def free(self, seq_id):
        del self.cache[seq_id]
```

注意 `k` 的形状必须是 `[n, H, D]`：decode 时就算只有 1 个 token，也要是 `[1, H, D]` 而不是 `[H, D]`，否则 `cat(dim=0)` 拼的是 head 维，形状不报错但结果是错的。

decode 一步的流程：新 token 的 K、V 先 `append` 进去，再用 `get()` 拿出全部历史 K、V 做 attention。

### 1.1 问题：每一步都在复制全部历史

- **每步 decode 都完整复制一遍**：第 n 步要把前 n 个 token 的 K、V 拼成一个新张量，生成 N 个 token 总共复制 O(N²) 次。
- **显存峰值翻倍**：拼接时，旧的小张量和新拼出来的连续张量同时存在。
- **大量零碎的小分配**：每个 token 一个小张量，显存分配器负担重，也容易产生碎片。

根源在于：KV 是零散存的，但 attention 想要连续的。那就一开始就存成连续的。

## 2. 预分配连续空间

每个 sequence 按最大长度预先分配一整块连续显存，新 token 直接写到末尾，`get` 只是切片，不复制。

```python
class PreallocKVCache:
    def __init__(self, max_len, num_heads, head_dim):
        self.shape = (max_len, num_heads, head_dim)
        self.kv = {}     # seq_id -> (K buffer, V buffer)
        self.lens = {}   # seq_id -> 当前长度

    def append(self, seq_id, k, v):   # k, v: [n, H, D]
        if seq_id not in self.kv:
            self.kv[seq_id] = (torch.empty(self.shape, device="cuda"),
                               torch.empty(self.shape, device="cuda"))
            self.lens[seq_id] = 0

        K, V = self.kv[seq_id]
        length = self.lens[seq_id]
        n = k.shape[0]
        assert length + n <= self.shape[0], f"seq {seq_id} 超过 max_len {self.shape[0]}"
        K[length:length + n] = k
        V[length:length + n] = v
        self.lens[seq_id] = length + n

    def get(self, seq_id):
        K, V = self.kv[seq_id]
        length = self.lens[seq_id]
        return K[:length], V[:length]   # 切片是 view，不复制

    def free(self, seq_id):
        del self.kv[seq_id]
        del self.lens[seq_id]
```

### 2.1 问题：预留了但用不上

以 13B 模型为例，每个 token 的 KV Cache 大约 0.8MB（40 层 × 5120 维 × K 和 V 两份 × 2 Bytes）。

- **内部碎片**：按 `max_len = 2048` 预留，每个 sequence 要占 1.6GB。如果平均只用 500 个 token，大约 75% 的预留空间是空的，而且别的 sequence 也用不了。
- **长度事先不知道**：请求开始时不知道 decode 会生成多少 token，只能按最坏情况预留。
- **必须事先定上限**：`max_len` 定小了，长请求放不下；定大了，就是上面说的浪费。代码里的 `assert` 不能省：decode 时越界写入不会报错，`[1, H, D]` 会被广播进一个 0 行的空切片，新 token 被悄悄丢掉。

vLLM 论文统计，现有系统里 60% ~ 80% 的 KV Cache 显存被浪费了。显存浪费直接意味着 batch size 上不去，吞吐也就上不去。

## 3. 一个大池子，按需切连续区间

改进一下：所有 sequence 共享一个大池子，按实际需要切一段连续区间，结束后还回去。但 sequence 长度会增长，区间大小又不一，很快就会出现：

```text
池子:  [ A A A A | 空 空 | B B B | 空 | C C C C C | 空 空 空 ]
新请求 D 需要 4 个连续位置：总空闲有 6 个，但最长的连续空洞只有 3 个 → 放不下
```

这就是**外部碎片**。只要还要求 KV Cache 必须连续存放，就绕不开。于是问题变成：**KV Cache 真的必须连续存吗？**

## 4. Paged KV Cache：固定大小的 Block + Block Table

借用操作系统虚拟内存分页的思路：

- 把显存切成固定大小的 block，比如每块存 16 个 token 的 K、V。
- 每个 sequence 维护一张 block table，把逻辑 block 号映射到物理 block 号。
- 物理 block 不需要连续，写满一块再领一块。

```python
class BlockAllocator:
    def __init__(self, num_blocks):
        self.free_blocks = list(range(num_blocks))

    def alloc(self):
        return self.free_blocks.pop()

    def release(self, block_ids):
        self.free_blocks.extend(block_ids)


class PagedKVCache:
    def __init__(self, num_blocks, block_size, num_heads, head_dim):
        self.B = block_size
        self.k_pool = torch.empty(num_blocks, block_size, num_heads, head_dim, device="cuda")
        self.v_pool = torch.empty_like(self.k_pool)
        self.allocator = BlockAllocator(num_blocks)
        self.block_tables = {}   # seq_id -> [physical block ids]
        self.lens = {}           # seq_id -> 当前长度

    def append(self, seq_id, k, v):   # k, v: [n, H, D]
        if seq_id not in self.block_tables:
            self.block_tables[seq_id] = []
            self.lens[seq_id] = 0

        table = self.block_tables[seq_id]
        pos = self.lens[seq_id]
        for i in range(k.shape[0]):
            if pos % self.B == 0:     # 当前 block 写满了，再领一块
                table.append(self.allocator.alloc())
            block, offset = table[pos // self.B], pos % self.B
            self.k_pool[block, offset] = k[i]
            self.v_pool[block, offset] = v[i]
            pos += 1
        self.lens[seq_id] = pos

    def get(self, seq_id):            # 朴素读法：按 block table 拼回连续的，见第 5 节
        table = torch.tensor(self.block_tables[seq_id], device="cuda")
        n = self.lens[seq_id]
        k = self.k_pool[table].flatten(0, 1)[:n]   # [n, H, D]
        v = self.v_pool[table].flatten(0, 1)[:n]
        return k, v

    def free(self, seq_id):
        self.allocator.release(self.block_tables[seq_id])
        del self.block_tables[seq_id]
        del self.lens[seq_id]
```

![Request A 的 Logical Blocks 通过 Block Table 映射到 GPU KV Cache Pool 中的 Physical Blocks](/images/block-table.png)

回头对照前面几版的问题：

| 问题 | list + cat | 预分配连续 | 池子切连续区间 | Paged |
| --- | --- | --- | --- | --- |
| 存储时复制历史 | 每步都复制 | 不复制 | 扩容时要搬 | 不复制 |
| 预留了但没用上 | 无 | 按 max_len 预留，浪费大 | 较少 | 最多浪费最后一个 block（< 16 个 token） |
| 外部碎片 | 有（大量小分配） | 有 | 有 | 没有，任何空闲 block 都能用 |

## 5. Attention 怎么读不连续的 KV：这才是 Paged Attention

上一节解决的是“怎么存”，这一节解决“怎么读”。`PagedKVCache.get` 用的是最好理解的读法：先按 block table 把 KV 拼回连续的，再调用普通的 attention。

但这又回到了第 1 节的老问题：每一步 decode 都要把全部历史 KV 复制一份连续的出来，省下的显存又花在了临时副本上，还多了一遍显存读写。

真正的 Paged Attention kernel 把 block table 直接作为参数传进 kernel。kernel 计算第 `pos` 个 token 时，按 `table[pos // B]` 找到物理 block、按 `pos % B` 找到 block 内偏移，直接从池子里读 K、V，不会拼出连续副本。

所以 Paged Attention 不只是一种显存管理方式：**存的方式（block + block table）和 kernel 的读法是一起设计的。**

## 6. 延伸

### 6.1 Block 共享与 Copy-on-Write

多个请求前缀相同（比如同一个 system prompt），或者一个请求做并行采样时，它们的 block table 可以指向同一批物理 block，用引用计数管理。只有某个请求要往共享 block 里写新 token 时，才复制一份（copy-on-write）。这个思路在第 5 章 Prefix Caching 里会继续展开。

### 6.2 Block Size 的取舍

- block 越小：最后一块的浪费越少。
- block 越大：block table 越短，kernel 里间接寻址的开销越小，访存也更连续。

vLLM 默认 block size 是 16。
