<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { api } from '../api/client'
import DataTable from '../components/DataTable.vue'
import EChart from '../components/EChart.vue'
import ErrorBanner from '../components/ErrorBanner.vue'
import LoadingBlock from '../components/LoadingBlock.vue'
import { decimal, percent, score } from '../utils/format'

const route = useRoute()
const topic = ref(null)
const loading = ref(true)
const error = ref('')

const termOption = computed(() => {
  if (!topic.value) return {}
  const terms = topic.value.terms
  return {
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (params) => {
        const item = terms[params[0].dataIndex]
        return `${item.term}<br/>权重 ${decimal(item.weight, 4)}<br/>主题内占比 ${percent(
          item.share_within_topic,
          2,
        )}`
      },
    },
    grid: { left: 96, right: 30, top: 12, bottom: 28 },
    xAxis: { type: 'value', name: '权重' },
    yAxis: {
      type: 'category',
      inverse: true,
      data: terms.map((item) => item.term),
      axisLabel: { fontSize: 12 },
    },
    series: [
      {
        type: 'bar',
        data: terms.map((item) => item.weight),
        itemStyle: { color: topic.value.model === 'lda' ? '#2457d6' : '#0f8f7e' },
      },
    ],
  }
})

const columns = [
  { key: 'rank', label: '名次', align: 'right' },
  { key: 'episode_name', label: '代表单集' },
  { key: 'show_name', label: '节目' },
  { key: 'weight', label: '权重', align: 'right' },
]

async function load() {
  loading.value = true
  error.value = ''
  try {
    topic.value = await api.topic(route.params.model, route.params.topicId)
  } catch (err) {
    error.value = err.message
  } finally {
    loading.value = false
  }
}

watch(() => [route.params.model, route.params.topicId], load)
onMounted(load)
</script>

<template>
  <main class="page">
    <div class="page-head">
      <div>
        <h1>主题详情</h1>
        <p v-if="topic">
          {{ topic.label }} · 文档占比 {{ percent(topic.doc_share, 2) }} · 平均权重
          {{ decimal(topic.mean_weight, 4) }}
        </p>
      </div>
      <RouterLink to="/topics" class="btn">返回主题列表</RouterLink>
    </div>

    <ErrorBanner v-if="error" :message="error" />
    <LoadingBlock v-if="loading" />

    <template v-else-if="topic">
      <div class="grid two-col">
        <section class="card">
          <h2>20 个主题词</h2>
          <EChart :option="termOption" height="520px" />
          <p class="small muted" style="margin-bottom: 0">{{ topic.share_note }}</p>
        </section>
        <section class="card">
          <h2>代表单集</h2>
          <DataTable :columns="columns" :rows="topic.representatives">
            <template #episode_name="{ row }">
              <RouterLink :to="`/episodes/${encodeURIComponent(row.episode_uri)}`">
                {{ row.episode_name || row.episode_uri }}
              </RouterLink>
            </template>
            <template #weight="{ row }">{{ score(row.weight) }}</template>
          </DataTable>
          <h3 style="margin-top: 18px">高权重词</h3>
          <div style="display: flex; gap: 6px; flex-wrap: wrap">
            <span v-for="item in topic.terms.slice(0, 10)" :key="item.term" class="badge blue">
              {{ item.term }}
            </span>
          </div>
          <h3 style="margin-top: 18px">主题说明</h3>
          <p class="small muted" style="margin: 0">
            主题由模型词项分布给出，不等同于人工题材分类。若出现广告/模板残留词，
            应视为第 2 阶段清洗边界，不能当作题材解释。
          </p>
        </section>
      </div>

      <section class="card mt-16">
        <h2>Top 3 代表单集标题</h2>
        <ol style="margin: 0; padding-left: 20px">
          <li v-for="(title, index) in topic.top_episodes" :key="index">{{ title || '—' }}</li>
        </ol>
      </section>
    </template>
  </main>
</template>
