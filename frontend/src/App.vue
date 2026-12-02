<script setup>
import { RouterLink, RouterView } from 'vue-router'
</script>

<template>
  <div class="app-shell">
    <header class="topbar">
      <div class="topbar-inner">
        <div class="brand">Spotify 播客分析 <span>· 内容推荐</span></div>
        <nav class="nav-links">
          <RouterLink to="/">总览</RouterLink>
          <RouterLink to="/charts">榜单</RouterLink>
          <RouterLink to="/markets">市场</RouterLink>
          <RouterLink to="/topics">主题</RouterLink>
          <RouterLink to="/evaluation">实验评测</RouterLink>
        </nav>
      </div>
    </header>
    <RouterView />
  </div>
</template>
