import{_ as n,o as s,c as e,a3 as i}from"./chunks/framework.B_UYFKJP.js";const h=JSON.parse('{"title":"第 9 章 KV Cache Disaggregation","description":"","frontmatter":{},"headers":[],"relativePath":"ai-infra-notes/distributed-inference/KV-Cache-Disaggregation.md","filePath":"ai-infra-notes/distributed-inference/KV-Cache-Disaggregation.md"}'),p={name:"ai-infra-notes/distributed-inference/KV-Cache-Disaggregation.md"};function t(l,a,c,o,r,g){return s(),e("div",null,[...a[0]||(a[0]=[i(`<h1 id="第-9-章-kv-cache-disaggregation" tabindex="-1">第 9 章 KV Cache Disaggregation <a class="header-anchor" href="#第-9-章-kv-cache-disaggregation" aria-label="Permalink to &quot;第 9 章 KV Cache Disaggregation&quot;">​</a></h1><p>传统架构中，每个 inference instance 都有自己的 KV Cache。但假设用户第一次请求被分配到 GPU 0，产生了很长的 KV Cache。 第二次请求被分配到 GPU 1，但是 GPU 1 没有之前的 KV，可能需要重新 Prefill。KV Cache Disaggregation 可以将部分 Cache 独立管理。</p><div class="language-text vp-adaptive-theme"><button title="Copy Code" class="copy"></button><span class="lang">text</span><pre class="shiki shiki-themes github-light github-dark vp-code" tabindex="0"><code><span class="line"><span> GPU 0            GPU 1            GPU 2</span></span>
<span class="line"><span>┌────────┐       ┌────────┐       ┌────────┐</span></span>
<span class="line"><span>│ Model  │       │ Model  │       │ Model  │</span></span>
<span class="line"><span>│ Hot KV │       │ Hot KV │       │ Hot KV │</span></span>
<span class="line"><span>└───┬────┘       └───┬────┘       └───┬────┘</span></span>
<span class="line"><span>    │                │                │</span></span>
<span class="line"><span>    └────────────────┼────────────────┘</span></span>
<span class="line"><span>                     ↓</span></span>
<span class="line"><span>          Shared KV Cache Layer</span></span>
<span class="line"><span>          ┌──────────────────┐</span></span>
<span class="line"><span>          │ CPU DRAM         │</span></span>
<span class="line"><span>          │ Remote Memory    │</span></span>
<span class="line"><span>          │ Local SSD        │</span></span>
<span class="line"><span>          │ Remote Storage   │</span></span>
<span class="line"><span>          └──────────────────┘</span></span></code></pre></div><p>这样不同的 inference workers 可以根据需要获取和复用 KV Cache。注意，通常仍会将当前 Attention 频繁使用的 KV 保留或加载到本地 GPU HBM，否则每生成一个 token 都跨网络读取大量 KV，会产生严重的通信开销。</p><p>主要解决的问题</p><ul><li>GPU HBM 容量有限。</li><li>跨 replica 复用 KV Cache。</li><li>Multi-turn conversation。</li><li>Agent 长上下文和重复前缀。</li><li>减少重复 Prefill。</li><li>Compute 和 Storage 独立扩容。</li></ul>`,6)])])}const V=n(p,[["render",t]]);export{h as __pageData,V as default};
