<script setup>
defineProps({
  title: { type: String, default: '暂无数据' },
  message: { type: String, default: '' },
  tone: { type: String, default: 'info' },
})
</script>

<template>
  <div class="notice" :class="tone">
    <strong>{{ title }}</strong>
    <div v-if="message" class="small" style="margin-top: 4px">{{ message }}</div>
  </div>
</template>
