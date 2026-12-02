<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { api } from '../api/client'
import EChart from '../components/EChart.vue'
import ErrorBanner from '../components/ErrorBanner.vue'
import LoadingBlock from '../components/LoadingBlock.vue'
import { decimal, percent } from '../utils/format'

const model = ref('lda')
const topics = ref([])
const loading = ref(true)
const error = ref('')

const docShareOption = computed(() => {
  const items = topics.value
  return {
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (params) => {
        const item = items[params[0].dataIndex]
        return `${item.label}<br/>文档占比 ${percent(item.doc_share, 2)}<br/>平均权重 ${decimal(
          item.mean_weight,
          4,
        )}`
      },
    },
    grid: { left: 52, right: 20, top: 18, bottom: 52 },
    xAxis: {
      type: 'category',
      data: items.map((item) => item.label),
      axisLabel: { rotate: 42, fontSize: 11 },
    },
    yAxis: { type: 'value', name: '文档占比', axisLabel: { formatter: (v) => `${(v * 100).toFixed(0)}%` } },
    series: [
      {
        type: 'bar',
        data: items.map((item) => item.doc_share),
        itemStyle: { color: model.value === 'lda' ? '#2457d6' : '#0f8f7e' },
      },
    ],
  }
})

async function load() {
  loading.value = true
  error.value = ''
  try {
    const data = await api.topics(model.value)
    topics.value = data.items
  } catch (err) {
    error.value = err.message
  } finally {
    loading.value = false
  }
}

watch(model, load)
onMounted(load)
</script>

<template>
  <main class="page">
    <div class="page-head">
      <div>
        <h1>主题分布</h1>
        <p>
          LDA K=15、NMF K=20；主题名只由高权重词与代表单集给出，不是人工题材标签。
          点击主题查看 20 个主题词与代表单集。
        </p>
      </div>
    </div>

    <ErrorBanner v-if="error" :message="error" />

    <div class="tabs">
      <button class="tab" :class="{ active: model === 'lda' }" @click="model = 'lda'">
        LDA · K=15
      </button>
      <button class="tab" :class="{ active: model === 'nmf' }" @click="model = 'nmf'">
        NMF · K=20
      </button>
    </div>

    <LoadingBlock v-if="loading" />

    <template v-else>
      <section class="card">
        <h2>{{ model.toUpperCase() }} 各主题文档占比</h2>
        <EChart :option="docShareOption" height="330px" />
        <p class="small muted" style="margin-bottom: 0">
          doc_share 为主题在 59,183 条语料中的平均文档占比；不同 K 的占比不可直接横向比较。
        </p>
      </section>

      <div class="section-title">
        <h2>主题卡片</h2>
        <div class="rule"></div>
        <span class="badge">{{ topics.length }} 个主题</span>
      </div>

      <div class="topic-grid">
        <RouterLink
          v-for="topic in topics"
          :key="topic.label"
          class="topic-card"
          :to="`/topics/${topic.model}/${topic.topic_id}`"
        >
          <div class="topic-head">
            <strong>{{ topic.label }}</strong>
            <span class="badge blue">{{ percent(topic.doc_share, 2) }}</span>
          </div>
          <div class="terms">{{ topic.top_terms }}</div>
          <div class="small muted">
            代表单集：{{ topic.top_episodes[0] || '—' }}
          </div>
        </RouterLink>
      </div>
    </template>
  </main>
</template>
