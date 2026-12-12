<script setup lang="ts">
import { onMounted, onBeforeUnmount } from 'vue'

const TYPE_DELAY = 80
const START_DELAY = 300

let timer: ReturnType<typeof setTimeout> | undefined

onMounted(() => {
  const el = document.querySelector<HTMLElement>('.VPHero .text')
  if (!el || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return

  const fullText = el.textContent ?? ''
  const textNode = document.createTextNode('')
  const cursor = document.createElement('span')
  cursor.className = 'typewriter-cursor'
  cursor.textContent = '|'
  el.replaceChildren(textNode, cursor)

  let i = 0
  const type = () => {
    textNode.data = fullText.slice(0, ++i)
    if (i < fullText.length) timer = setTimeout(type, TYPE_DELAY)
  }
  timer = setTimeout(type, START_DELAY)
})

onBeforeUnmount(() => clearTimeout(timer))
</script>

<template>
  <span hidden />
</template>
