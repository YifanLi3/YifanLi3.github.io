<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import type { DefaultTheme } from 'vitepress'

const props = defineProps<{ path: string }>()

const { theme } = useData<DefaultTheme.Config>()

const sections = computed(() => {
  const sidebar = theme.value.sidebar
  if (!sidebar || Array.isArray(sidebar)) return []
  const entry = sidebar[props.path]
  return Array.isArray(entry) ? entry : entry?.items ?? []
})

function slugify(text: string) {
  return text.trim().toLowerCase().replace(/[^\w\u4e00-\u9fa5]+/g, '-').replace(/^-|-$/g, '')
}
</script>

<template>
  <template v-for="section in sections" :key="section.text">
    <h3 :id="slugify(section.text ?? '')">{{ section.text }}</h3>
    <ul>
      <li v-for="item in section.items" :key="item.link">
        <a :href="withBase(item.link ?? '')">{{ item.text }}</a>
      </li>
    </ul>
  </template>
</template>
