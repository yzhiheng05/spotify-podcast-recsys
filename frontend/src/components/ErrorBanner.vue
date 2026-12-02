<script setup>
defineProps({ message: { type: String, required: true } })
</script>

<template>
  <div class="notice error">
    <strong>请求失败</strong>
    <div class="small" style="margin-top: 4px">{{ message }}</div>
  </div>
</template>
