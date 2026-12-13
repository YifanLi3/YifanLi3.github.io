# Overview

## 1. 为什么需要Sandbox
假设你有一台电脑，上面存着照片、银行卡信息、工作文件，以及各种软件。你让 AI 帮你写一个程序，计算 1 到 100 的总和。但是，LLM 本身只是一个生成文字和代码的模型。它需要一个真正的计算环境来执行代码。最简单的方法，就是让 AI 直接在你的电脑上运行代码。

但这样有一个问题：万一 AI 写错了代码，删除了你的文件，或者运行了一个永远不会结束的程序呢？所以我们需要给 AI 一个独立的房间，让它在里面工作。这个房间就是 Sandbox（沙箱）。

这个房间就是 Sandbox（沙箱）。

## 2. Sandbox 到底是谁创建的？

## 3. 完整的 Sandbox 是怎么做出来的？
1. Process Execution
   
   让 AI 能够执行程序。

   学习 Python subprocess、Linux Process
2. Isolation
   
   让 AI 只能访问自己的环境。

   学习 Namespace、Filesystem、Permissions
3. Resource Control
   
   限制 AI 使用 CPU、内存等资源。

   学习 cgroups、Resource Management
4. Container Runtime
   
   自动创建和销毁隔离环境。

   学习 Docker、runc、containerd
5. Virtualization
   
   提供更强的隔离边界。

   学习 KVM、Firecracker、MicroVM
6. Distributed Sandbox Platform
   
   同时管理成千上万个 Sandbox。

   学习 Scheduling、Networking、Storage
7. Performance Optimization
   
   让 Sandbox 创建得更快、占用资源更少。
   
   学习 Snapshot、Copy-on-Write、Lazy Loading