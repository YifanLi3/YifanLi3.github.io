import { defineConfig, type DefaultTheme } from 'vitepress'
import { mkdirSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'

// 顶部导航：与 Datawhale 使用相同的组织方式
const nav: DefaultTheme.NavItem[] = [
  {
    text: 'Home',
    link: '/'
  },
  {
    text: 'AI Infra 101',
    items: [
      { text: 'Overview', link: '/ai-infra-notes/' },
      { text: 'Part I — Foundations', link: '/fundamentals/Mathematics' },
      { text: 'Part II — Inference Techniques', link: '/inference/Prefill-and-Decode' },
      { text: 'Part III — Parallelism Techniques', link: '/parallelism/Four-parallelism' },
      { text: 'Part IV — SGLang-Omni', link: '/sglang-omni/DiT' }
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
        link: '/fundamentals/Mathematics'
      },
      {
        text: '第 2 章 Benchmark',
        link: '/fundamentals/Benchmark'
      },
      {
        text: '第 3 章 Profilling',
        link: '/fundamentals/Profilling'
      },
      {
        text: '第 4 章 MoE',
        link: '/fundamentals/MoE'
      },
      {
        text: '第 5 章 Kernel',
        link: '/fundamentals/Kernel'
      }
    ]
  },
  {
    text: 'Part II — Inference Techniques',
    collapsed: false,
    items: [
      {
        text: '第 1 章 Prefill and Decode',
        link: '/inference/Prefill-and-Decode'
      },
      {
        text: '第 2 章 Paged Attention',
        link: '/inference/Paged-Attention'
      },
      {
        text: '第 3 章 Continuous Batching',
        link: '/inference/Continuous-Batching'
      },
      {
        text: '第 4 章 Prefix Caching',
        link: '/inference/Prefix-Caching'
      },
      {
        text: '第 5 章 Speculative Decoding',
        link: '/inference/Speculative-Decoding'
      }
    ]
  },
  {
    text: 'Part III — Parallelism Techniques',
    collapsed: false,
    items: [
      {
        text: '第 1 章 四种 Parallelism',
        link: '/parallelism/Four-parallelism'
      },
      {
        text: '第 2 章 TP (Tensor Parallelism)',
        link: '/parallelism/Tensor-parallelism'
      },
      {
        text: '第 3 章 PP (Pipeline Parallelism)',
        link: '/parallelism/Pipeline-parallelism'
      },
      {
        text: '第 4 章 DP (Data Parallelism)',
        link: '/parallelism/Data-parallelism'
      },
      {
        text: '第 5 章 EP (Expert Parallelism)',
        link: '/parallelism/Expert-parallelism'
      }
    ]
  },
  {
    text: 'Part IV — SGLang-Omni',
    collapsed: false,
    items: [
      {
        text: '第 1 章 DiT',
        link: '/sglang-omni/DiT'
      }
    ]
  }
]

// Agent Sandbox 101 左侧目录
const agentSandboxSidebar: DefaultTheme.SidebarItem[] = [
  {
    text: 'Agent Sandbox 101',
    collapsed: false,
    items: [
      {
        text: '简介',
        link: '/agent-sandbox/'
      }
    ]
  }
]

const sidebar: DefaultTheme.Sidebar = {
  '/ai-infra-notes/': infraSidebar,
  '/fundamentals/': infraSidebar,
  '/inference/': infraSidebar,
  '/parallelism/': infraSidebar,
  '/sglang-omni/': infraSidebar,
  '/agent-sandbox/': agentSandboxSidebar
}

// AI Infra 101 目录页由侧边栏自动生成，不要手动编辑 docs/ai-infra-notes/index.md
const notesIndexContent = [
  '# AI Infra 101',
  '',
  'Welcome to my AI Infrastructure learning notes!',
  '',
  'This site documents my exploration of LLM inference, GPU computing, and distributed systems.',
  '',
  '## 📚 Learning Topics',
  ''
]

for (const section of infraSidebar) {
  if (!section.text || !section.items) continue

  notesIndexContent.push(`### ${section.text}`, '')

  for (const item of section.items) {
    if (item.text && item.link) {
      notesIndexContent.push(`- [${item.text}](${item.link})`)
    }
  }

  notesIndexContent.push('')
}

const notesIndexDir = resolve(process.cwd(), 'docs/ai-infra-notes')
mkdirSync(notesIndexDir, { recursive: true })
writeFileSync(
  resolve(notesIndexDir, 'index.md'),
  notesIndexContent.join('\n'),
  'utf-8'
)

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
