# 第 6 章 Speculative Decoding

普通方式是大模型一个个生成这些字,投机方式是小模型先猜一批,大模型每轮验证一批,对的就直接保留,错的当场纠正

## 1. 什么是DFlash

![Draft Model 生成候选 tokens，Target Model 一次 Forward 并行验证](/images/speculative-decoding-verify.png)


### 1.1 小模型怎么能够猜一批？

![Speculative decoding 的接受与重新采样规则](/images/speculative-decoding-acceptance.png)

它先一个个出，攒成一批，再一起交给大模型验，省在“小模型跑几步便宜”。

举例：prompt是：我 喜欢 吃，输出：我喜欢吃苹果很甜

用同一段已知上下文, 加上“这里是第4”和“这里是第5”这样的位置信息,分别同时去猜两个位置的词。它不是先生成第4个,再把它喂回去生成第5个,而是两个都直接看“我喜欢”加位置编码,各自输出一个预测：

输入位置：  苹果         很           甜
算出来的：  苹果之后  很之后   甜之后
用来检查：  "很"         "填"    （全对的话白送一个字）

这个多出来的token就是anchor

```python
tempered = torch.softmax(logits / temperatures.unsqueeze(1), dim=-1)
sorted_probabilities, sorted_ids = tempered.sort(dim=-1, descending=True)
cumulative = sorted_probabilities.cumsum(dim=-1)
ranks = torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
kept = (ranks < top_ks.unsqueeze(1)) & (
```

### 1.2 如果没有全猜对

但通常有两种情况，上面这个例子是全部猜对的情况，这个anchor就作为新的draft的起点，再在这之后继续预测新的一批（比如猜三个），还有个情况是中间就猜错了，那么就从猜错的第一个词那里，替换成自己预测的token，但要如何替换呢？

- 最简单的，greedy，每次都选概率最大的那个词，替换掉draft猜错的token
- Fun-CosyVoice3 生成语音 token 时是随机采样（top-k、top-p 加温度）

用代码讲解一下随机采样这个方式：

```python
token_index = draft_tokens.long().unsqueeze(2)
target_at_draft = target[:, :draft_count].gather(2, token_index).squeeze(2)
draft_at_draft = draft_probabilities.gather(2, token_index).squeeze(2)
accepted = uniform_noise * draft_at_draft < target_at_draft
accepted_count = accepted.long().cumprod(dim=1).sum(dim=1)
```

假设draft token一次可以预测3个token，整个vocab size简单起见就设为5，那么如果是2个request，draft_tokens的维度就是[2, 3]，target就是[2, 4, 5]

- 首先将draft_tokens数据类型转换为int64，因为gather要求的，然后再通过unsqueeze增加一个维度
- 第二步按照token_index第3维对应的vocab位置得到每个token的预测概率，假设第一个request的token_index是[2, 0, 3]，那么就取[2, 0, 3]对应的预测概率[0.5 0.4 0.1]，最后再squeeze是因为用了gather后result是和token_index的维度一样，不再跟target维度一致，所以要把最后一维是1去掉

  ![用 draft tokens [2, 0, 3] 从 Target Model 概率中 gather 出 [0.5, 0.4, 0.1]](/images/target-probs-gather.png)

- 第三步类似第二步，区别在于第二步取的是主model对于3个token的预测概率，第三步是取draft mode对于3个token的预测概率
- 第四步用Speculative Decoding 的接受概率公式，得到accepted分布

  ![P_accept = min(1, p(x) / q(x))](/images/accept-probability.png)

  例如：

  | Token | Target p | Draft q | Acceptance Probability |
  | --- | --- | --- | --- |
  | 2 | 0.5 | 0.4 | 100% |
  | 0 | 0.4 | 0.5 | 80% |
  | 3 | 0.1 | 0.6 | 16.67% |

  假设随机数是uniform_noise = [0.7, 0.6, 0.5]，uniform_noise * draft_at_draft = [0.28, 0.30, 0.30]，和target = [0.50, 0.40, 0.10] 比较就得到 accepted = [True, True, False]

- 第五步**计算连续接受的 token 数量，假设 Draft Model 一次生成了五个 token，验证结果为：accepted = [True, True, False, True, True]，**正确答案是 `2`。**Speculative Decoding 只能接受连续的 token prefix。一旦某个 token 被拒绝，后面的 token 即使通过概率验证，也不能继续接受。**这是因为后面的 token 都是基于前面 draft token 的上下文生成的。如果第三个 token 被拒绝，第四、第五个 token 的生成上下文就可能不再正确。
    - `cumprod` 是 cumulative product，即累计乘积。**[True, True, False, True, True] —> [1, 1, 0, 0, 0]**

In speculative decoding, the draft model first samples a token. The target model then calculates the acceptance probability by dividing its own probability of that token by the draft model's probability, capped at 1. A random number is generated to determine whether to accept or reject the token. If the token is rejected, we subtract the draft probability distribution from the target probability distribution, set negative values to zero, normalize the remaining probabilities, and sample a replacement token.

## 2. 什么是Eagle3

EAGLE-3 则是小模型借助大模型的中间特征,一个词一个词地猜,攒出一批再交给大模型。

## 3. 什么是DSpark

DSpark 结合两种思路,用并行打底,再加一点逐步计算加强前后依赖,但不是单纯逐个猜,也不完全像 DFlash 那样一次性并行猜完。
