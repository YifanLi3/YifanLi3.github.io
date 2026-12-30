# 第 3 章 CUDA Stream and Async Execution

## 七个问题
### CUDA kernel launch 为什么通常是 asynchronous？
首先要区分两个动作：
- CPU 向 GPU 提交计算任务。
- GPU 实际执行计算任务。
CUDA kernel launches are asynchronous with respect to the host. The CPU submits work to a CUDA stream and continues execution without waiting for the GPU to finish. This allows CPU work and GPU computation to overlap, while execution ordering within the stream preserves data dependencies.

### CUDA Stream 和 CUDA Event 是什么？
CUDA Stream 可以理解成一个 GPU operation 的有序任务队列。一个 Stream 里面可以包含 kernel launch、memory copy、event recording 等操作。

CUDA Event 可以理解成在 Stream 中插入的一个完成标记。是让 GPU Stream 等待 Event，而不是让 CPU 停在那里等待。CUDA Event 主要有两个用途：跨 Stream 的依赖管理，以及测量 GPU execution time。

A CUDA stream is an ordered queue of GPU operations. Operations within the same stream execute in order, while independent operations in different streams may execute concurrently. A CUDA event represents a point in a stream and can be used for cross-stream synchronization and performance measurement.