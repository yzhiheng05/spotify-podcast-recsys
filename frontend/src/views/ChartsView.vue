<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { api } from '../api/client'
import DataTable from '../components/DataTable.vue'
import EmptyState from '../components/EmptyState.vue'
import ErrorBanner from '../components/ErrorBanner.vue'
import LoadingBlock from '../components/LoadingBlock.vue'
import { minutes, number } from '../utils/format'

const filters = ref(null)
const date = ref('')
const market = ref('us')
const page = ref(1)
const pageSize = 25
const data = ref(null)
const loading = ref(false)
const error = ref('')
const initialized = ref(false)

const columns = [
  { key: 'rank', label: '名次', align: 'right' },
  { key: 'rank_move', label: '变化' },
  { key: 'episode_name', label: '单集' },
  { key: 'show_name', label: '节目' },
  { key: 'duration_min', label: '时长', align: 'right' },
]

const isMissing = computed(
  () => data.value && !data.value.found && data.value.reason === 'no_chart_for_date',
)

async function loadFilters() {
  try {
    filters.value = await api.chartFilters()
    date.value = filters.value.default.date
    market.value = filters.value.default.market
    initialized.value = true
    await loadChart()
  } catch (err) {
    error.value = err.message
  }
}

async function loadChart() {
  if (!initialized.value) return
  loading.value = true
  error.value = ''
  try {
    data.value = await api.charts({
      date: date.value,
      market: market.value,
      page: page.value,
      page_size: pageSize,
    })
  } catch (err) {
    error.value = err.message
  } finally {
    loading.value = false
  }
}

function moveClass(move) {
  if (move === 'UP') return 'green'
  if (move === 'DOWN') return 'amber'
  if (move === 'NEW') return 'blue'
  return ''
}

watch([date, market], () => {
  page.value = 1
  loadChart()
})

watch(page, loadChart)

onMounted(loadFilters)
</script>

<template>
  <main class="page">
    <div class="page-head">
      <div>
        <h1>榜单总览</h1>
        <p>按日期与市场查看完整 Top200；名次只表示该市场该日的榜内位置。</p>
      </div>
      <span v-if="filters" class="badge">
        {{ filters.window.available_days }} 有效日 / {{ filters.window.calendar_days }} 日历日
      </span>
    </div>

    <ErrorBanner v-if="error" :message="error" />

    <template v-if="filters">
      <section class="card">
        <div class="controls">
          <div class="field">
            <label for="chart-date">日期</label>
            <input
              id="chart-date"
              v-model="date"
              class="input"
              type="date"
              :min="filters.window.start"
              :max="filters.window.end"
            />
          </div>
          <div class="field">
            <label for="chart-market">市场</label>
            <select id="chart-market" v-model="market" class="select">
              <option v-for="item in filters.markets" :key="item" :value="item">
                {{ item }}
              </option>
            </select>
          </div>
          <div class="field">
            <label>窗口</label>
            <div class="small muted" style="padding-top: 8px">
              {{ filters.window.start }} — {{ filters.window.end }}
            </div>
          </div>
        </div>

        <div class="notice small" style="margin-bottom: 14px">
          {{ filters.note }}
          研究窗口 {{ filters.window.calendar_days }} 个日历日，有榜单
          {{ filters.window.available_days }} 天，缺档
          {{ filters.window.missing_days }} 天。
        </div>

        <LoadingBlock v-if="loading" />

        <EmptyState
          v-else-if="isMissing"
          title="该日期无榜单数据（数据集缺档）"
          :message="`${date} 没有该市场的 Top200 记录。这不是加载失败，分析时不做插值或补零。`"
          tone="warn"
        />

        <template v-else-if="data && data.found">
          <div class="small muted" style="margin-bottom: 8px">
            {{ data.date }} · {{ data.market }} · 共 {{ number(data.total) }} 条
          </div>
          <DataTable :columns="columns" :rows="data.items" empty-text="该页没有记录">
            <template #rank_move="{ row }">
              <span v-if="row.rank_move" class="badge" :class="moveClass(row.rank_move)">
                {{ row.rank_move }}
              </span>
              <span v-else class="muted">—</span>
            </template>
            <template #episode_name="{ row }">
              <RouterLink :to="`/episodes/${encodeURIComponent(row.episode_uri)}`">
                {{ row.episode_name || row.episode_uri }}
              </RouterLink>
            </template>
            <template #duration_min="{ row }">{{ minutes(row.duration_min) }}</template>
          </DataTable>
          <div class="pager">
            <button class="btn" :disabled="page <= 1" @click="page -= 1">上一页</button>
            <span>第 {{ data.page }} / {{ data.total_pages }} 页</span>
            <button class="btn" :disabled="page >= data.total_pages" @click="page += 1">
              下一页
            </button>
          </div>
        </template>

        <EmptyState v-else title="没有可显示的榜单记录" tone="warn" />
      </section>
    </template>
    <LoadingBlock v-else-if="!error" text="正在加载日期与市场…" />
  </main>
</template>
