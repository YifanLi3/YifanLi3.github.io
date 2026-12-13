import { defineConfig, type DefaultTheme } from 'vitepress'

const nav: DefaultTheme.NavItem[] = [
  {
    text: 'Home',
    link: '/'
  },
  {
    text: 'AI Infra 101',
    items: [
      { text: 'Overview', link: '/ai-infra-notes/' },
      { text: 'Part I — Foundations', link: '/ai-infra-notes/fundamentals/Mathematics' },
      { text: 'Part II — Inference Techniques', link: '/ai-infra-notes/inference/Prefill-and-Decode' },
      { text: 'Part III — Parallelism Techniques', link: '/ai-infra-notes/parallelism/Four-parallelism' },
      { text: 'Part IV — SGLang-Omni', link: '/ai-infra-notes/sglang-omni/DiT' }
    ]
  },
  {
    text: 'Agent Sandbox 101',
    link: '/agent-sandbox/'
  }
]

// AI Infra 101 左侧目录
const infraSidebar: DefaultTheme.SidebarItem[] = [
  {
    text: 'Part I — Foundations',
    collapsed: false,
    items: [
      {
        text: '第 1 章 Mathematics',
        link: '/ai-infra-notes/fundamentals/Mathematics'
      },
      {
        text: '第 2 章 Benchmark',
        link: '/ai-infra-notes/fundamentals/Benchmark'
      },
      {
        text: '第 3 章 Profilling',
        link: '/ai-infra-notes/fundamentals/Profilling'
      },
      {
        text: '第 4 章 MoE',
        link: '/ai-infra-notes/fundamentals/MoE'
      },
      {
        text: '第 5 章 Kernel',
        link: '/ai-infra-notes/fundamentals/Kernel'
      }
    ]
  },
  {
    text: 'Part II — Inference Techniques',
    collapsed: false,
    items: [
      {
        text: '第 1 章 Prefill and Decode',
        link: '/ai-infra-notes/inference/Prefill-and-Decode'
      },
      {
        text: '第 2 章 Paged Attention',
        link: '/ai-infra-notes/inference/Paged-Attention'
      },
      {
        text: '第 3 章 Continuous Batching',
        link: '/ai-infra-notes/inference/Continuous-Batching'
      },
      {
        text: '第 4 章 Prefix Caching',
        link: '/ai-infra-notes/inference/Prefix-Caching'
      },
      {
        text: '第 5 章 Speculative Decoding',
        link: '/ai-infra-notes/inference/Speculative-Decoding'
      }
    ]
  },
  {
    text: 'Part III — Parallelism Techniques',
    collapsed: false,
    items: [
      {
        text: '第 1 章 四种 Parallelism',
        link: '/ai-infra-notes/parallelism/Four-parallelism'
      },
      {
        text: '第 2 章 TP (Tensor Parallelism)',
        link: '/ai-infra-notes/parallelism/Tensor-parallelism'
      },
      {
        text: '第 3 章 PP (Pipeline Parallelism)',
        link: '/ai-infra-notes/parallelism/Pipeline-parallelism'
      },
      {
        text: '第 4 章 DP (Data Parallelism)',
        link: '/ai-infra-notes/parallelism/Data-parallelism'
      },
      {
        text: '第 5 章 EP (Expert Parallelism)',
        link: '/ai-infra-notes/parallelism/Expert-parallelism'
      }
    ]
  },
  {
    text: 'Part IV — SGLang-Omni',
    collapsed: false,
    items: [
      {
        text: '第 1 章 DiT',
        link: '/ai-infra-notes/sglang-omni/DiT'
      }
    ]
  }
]

// Agent Sandbox 101 左侧目录
const agentSandboxSidebar: DefaultTheme.SidebarItem[] = [
  {
    text: 'Part I — Fundamentals',
    collapsed: false,
    items: [
      {
        text: 'Overview',
        link: '/agent-sandbox/fundamentals/Overview'
      },
      {
        text: '第 1 章 Process',
        link: '/agent-sandbox/fundamentals/Process'
      },
      {
        text: '第 2 章 System Call',
        link: '/agent-sandbox/fundamentals/System-Call'
      },
      {
        text: '第 3 章 Namespace',
        link: '/agent-sandbox/fundamentals/Namespace'
      },
      {
        text: '第 4 章 Filesystem',
        link: '/agent-sandbox/fundamentals/Filesystem'
      },
      {
        text: '第 5 章 Network Isolation',
        link: '/agent-sandbox/fundamentals/Network'
      },
      {
        text: '第 6 章 cgroups',
        link: '/agent-sandbox/fundamentals/Cgroups'
      },
      {
        text: '第 7 章 Seccomp & Capabilities',
        link: '/agent-sandbox/fundamentals/Seccomp'
      },
      {
        text: '第 8 章 Container Runtime',
        link: '/agent-sandbox/fundamentals/Container-Runtime'
      },
      {
        text: '第 9 章 Container 的边界与 gVisor',
        link: '/agent-sandbox/fundamentals/gVisor'
      },
      {
        text: '第 10 章 KVM / Firecracker',
        link: '/agent-sandbox/fundamentals/Firecracker'
      },
      {
        text: '第 11 章 Distributed Sandbox',
        link: '/agent-sandbox/fundamentals/Distributed-Sandbox'
      },
      {
        text: '第 12 章 Agent Sandbox 实战',
        link: '/agent-sandbox/fundamentals/Agent-Sandbox'
      }
    ]
  }
]

const sidebar: DefaultTheme.Sidebar = {
  '/ai-infra-notes/': infraSidebar,
  '/agent-sandbox/': agentSandboxSidebar
}

export default defineConfig({
  title: 'Yifan Li',
  description: 'Infra @ NVIDIA · AI Infra, Inference, Agent Sandbox',

  lang: 'zh-CN',
  base: '/',
  cleanUrls: true,

  markdown: {
    math: true
  },

  themeConfig: {
    nav,
    sidebar,

    search: {
      provider: 'local'
    },

    outline: {
      level: [2, 3],
      label: '本页目录'
    },

    docFooter: {
      prev: '上一页',
      next: '下一页'
    },

    returnToTopLabel: '返回顶部',
    sidebarMenuLabel: '菜单',
    darkModeSwitchLabel: '外观',
    lightModeSwitchTitle: '切换到浅色模式',
    darkModeSwitchTitle: '切换到深色模式',

    socialLinks: [
      {
        icon: 'github',
        link: 'https://github.com/YifanLi3/YifanLi3.github.io'
      }
    ]
  }
})
