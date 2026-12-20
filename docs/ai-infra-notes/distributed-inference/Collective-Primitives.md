# 第 2 章 Collective Primitives

## 1. 几种通信方式
### 1.1 纯拷贝类集合通信
纯拷贝类集合通信只负责重拍或者复制数据，而不对数据内容执行运算。Broadcast、AllGather、AlltoAll就属于这一类型，他们的主要区别在于每个rank贡献哪些输入、又会收到哪些输出。

shards：分片，就是比如在TP里，一个大权重矩阵被切成了tp_size块，每个gpu拿一块，这一块就叫做这个gpu的shard。
#### Broadcast
……
#### AllGather
每个rank贡献自己的一个分片，并且按照rank顺序收集所有分片。4个GPU上各1个元素的输入，最终在每块GPU上汇聚（拼接）成包含4个元素的输出[1, 2, 3, 4]

![AllGather](/images/allgather.png)

#### AlltoAll
……


### 1.2 规约类集合
#### AllReduce
每个rank上都会收到完成的reduce结果。
![AllReduce (SUM)](/images/allreduce.png)

#### ReduceScatter
每个 rank 提供一个完整的输入数组，但只接收归约后数组中分配给自己的那一份分片。
![ReduceScatter (SUM)](/images/reducescatter.png)

## 2. 判断不同通信方式的tensor shape
假设 TP=4，每张 GPU 的输入 Tensor Shape 都是 `[32, 4096]`。

| Collective | 每张 GPU 的输入 | 每张 GPU 的输出 |  |
| --- | --- | --- | --- |
| All-Reduce | [32, 4096] | [32, 4096] |  |
| All-Gather | [32, 4096] | [32, 16384] |  |
| Reduce-Scatter | [32, 4096] | [32, 1024] |  |

## 3. Pytorch实现


## 4. 举个例子何时用哪种方式
![TP=4 时 MLP 的 Column Parallel → Row Parallel 例子](/images/tp-mlp-example.png)

## 5. 