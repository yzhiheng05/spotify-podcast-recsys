<script setup>
import { onBeforeUnmount, onMounted, shallowRef, watch } from 'vue'
import echarts from '../echarts'

const props = defineProps({
  option: { type: Object, required: true },
  height: { type: String, default: '360px' },
})

const el = shallowRef(null)
let chart = null
let observer = null

function render() {
  if (chart && props.option) {
    chart.setOption(props.option, true)
  }
}

onMounted(() => {
  chart = echarts.init(el.value)
  render()
  observer = new ResizeObserver(() => chart && chart.resize())
  observer.observe(el.value)
})

watch(() => props.option, render, { deep: true })

onBeforeUnmount(() => {
  if (observer) observer.disconnect()
  if (chart) chart.dispose()
  chart = null
})
</script>

<template>
  <div ref="el" :style="{ width: '100%', height }"></div>
</template>
