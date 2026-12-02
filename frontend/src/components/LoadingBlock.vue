<script setup>
defineProps({ text: { type: String, default: '正在加载…' } })
</script>

<template>
  <div class="loading">{{ text }}</div>
</template>
