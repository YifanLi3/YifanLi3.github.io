import { h } from 'vue'
import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import CodeRain from './components/CodeRain.vue'
import Typewriter from './components/Typewriter.vue'
import SidebarToc from './components/SidebarToc.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout: () =>
    h(DefaultTheme.Layout, null, {
      'home-hero-before': () => [h(CodeRain), h(Typewriter)]
    }),
  enhanceApp({ app }) {
    app.component('SidebarToc', SidebarToc)
  }
} satisfies Theme
