<script setup lang="ts">
import { onMounted, onBeforeUnmount, ref } from 'vue'

const canvas = ref<HTMLCanvasElement | null>(null)

const CHARS = '01'
const FONT_SIZE = 16
const FRAME_INTERVAL = 50

let rafId = 0
let drops: number[] = []

function resize(el: HTMLCanvasElement) {
  const dpr = window.devicePixelRatio || 1
  el.width = window.innerWidth * dpr
  el.height = window.innerHeight * dpr
  el.getContext('2d')!.scale(dpr, dpr)
  const columns = Math.ceil(window.innerWidth / FONT_SIZE)
  drops = Array.from({ length: columns }, () => Math.floor(Math.random() * -50))
}

function onResize() {
  if (canvas.value) resize(canvas.value)
}

onMounted(() => {
  const el = canvas.value
  if (!el || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return

  const ctx = el.getContext('2d')!
  resize(el)
  window.addEventListener('resize', onResize)

  let last = 0
  const draw = (now: number) => {
    rafId = requestAnimationFrame(draw)
    if (now - last < FRAME_INTERVAL) return
    last = now

    // Fade previous frames toward transparent so the rain works on both light and dark backgrounds
    ctx.globalCompositeOperation = 'destination-out'
    ctx.fillStyle = 'rgba(0, 0, 0, 0.08)'
    ctx.fillRect(0, 0, window.innerWidth, window.innerHeight)
    ctx.globalCompositeOperation = 'source-over'

    ctx.font = `${FONT_SIZE}px monospace`
    ctx.fillStyle = '#76b900'
    for (let i = 0; i < drops.length; i++) {
      const char = CHARS[Math.floor(Math.random() * CHARS.length)]
      ctx.fillText(char, i * FONT_SIZE, drops[i] * FONT_SIZE)
      if (drops[i] * FONT_SIZE > window.innerHeight && Math.random() > 0.975) {
        drops[i] = 0
      }
      drops[i]++
    }
  }
  rafId = requestAnimationFrame(draw)
})

onBeforeUnmount(() => {
  cancelAnimationFrame(rafId)
  window.removeEventListener('resize', onResize)
})
</script>

<template>
  <canvas ref="canvas" class="code-rain" aria-hidden="true" />
</template>

<style scoped>
.code-rain {
  position: fixed;
  inset: 0;
  width: 100vw;
  height: 100vh;
  z-index: 0;
  pointer-events: none;
  opacity: 0.35;
}

:global(html:not(.dark)) .code-rain {
  opacity: 0.2;
}
</style>
