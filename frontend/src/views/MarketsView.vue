<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { api } from '../api/client'
import DataTable from '../components/DataTable.vue'
import EChart from '../components/EChart.vue'
import ErrorBanner from '../components/ErrorBanner.vue'
import LoadingBlock from '../components/LoadingBlock.vue'
import { decimal, number, percent } from '../utils/format'

const overview = ref(null)
const selected = ref('us')
const detail = ref(null)
const loading = ref(true)
const detailLoading = ref(false)
const error = ref('')

const markets = computed(() => (overview.value?.concentration || []).map((item) => item.region))

const hhiOption = computed(() => {
  if (!overview.value) return {}
  const rows = overview.value.concentration
  return {
    tooltip: { trigger: 'axis' },
    legend: { data: ['市场-日均值', '全窗口累计'] },
    grid: { left: 48, right: 18, top: 40, bottom: 34 },
    xAxis: { type: 'category', data: rows.map((row) => row.region) },
    yAxis: { type: 'value', name: 'HHI' },
    series: [
      {
        name: '市场-日均值',
        type: 'bar',
        data: rows.map((row) => row.mean_hhi),
        itemStyle: { color: '#2457d6' },
      },
      {
        name: '全窗口累计',
        type: 'bar',
        data: rows.map((row) => row.full_window_hhi),
        itemStyle: { color: '#9db8f5' },
      },
    ],
  }
})

const overlapOption = computed(() => {
  if (!overview.value) return {}
  const labels = markets.value
  const index = Object.fromEntries(labels.map((label, position) => [label, position]))
  const data = []
  let maxValue = 0
  for (const row of overview.value.overlap) {
    maxValue = Math.max(maxValue, Number(row.mean_jaccard) || 0)
    if (index[row.region_a] === undefined || index[row.region_b] === undefined) continue
    data.push([index[row.region_a], index[row.region_b], row.mean_jaccard])
    data.push([index[row.region_b], index[row.region_a], row.mean_jaccard])
  }
  return {
    tooltip: {
      formatter: (params) =>
        `${labels[params.value[0]]} × ${labels[params.value[1]]}<br/>Jaccard ${decimal(
          params.value[2],
          3,
        )}`,
    },
    grid: { left: 54, right: 24, top: 20, bottom: 54 },
    xAxis: { type: 'category', data: labels },
    yAxis: { type: 'category', data: labels },
    visualMap: {
      min: 0,
      max: maxValue || 1,
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: 0,
      inRange: { color: ['#eef3ff', '#9db8f5', '#2457d6'] },
    },
    series: [
      {
        type: 'heatmap',
        data,
        label: { show: true, formatter: (params) => decimal(params.value[2], 2) },
      },
    ],
  }
})

const rankMoveOption = computed(() => {
  if (!overview.value) return {}
  const rows = overview.value.rank_move
  const series = [
    ['DOWN', '#d97706'],
    ['NEW', '#2457d6'],
    ['UNCHANGED', '#94a3b8'],
    ['UNKNOWN_GAP', '#cbd5e1'],
    ['UP', '#0f8f7e'],
  ]
  return {
    tooltip: { trigger: 'axis' },
    legend: {},
    grid: { left: 56, right: 18, top: 42, bottom: 34 },
    xAxis: { type: 'category', data: rows.map((row) => row.region) },
    yAxis: { type: 'value', name: '记录数' },
    series: series.map(([key, color]) => ({
      name: key,
      type: 'bar',
      stack: 'total',
      data: rows.map((row) => row[key.toLowerCase() + '_n']),
      itemStyle: { color },
    })),
  }
})

const durationOption = computed(() => {
  if (!overview.value) return {}
  const rows = overview.value.duration
  return {
    tooltip: { trigger: 'axis' },
    legend: { data: ['均值', '中位数'] },
    grid: { left: 48, right: 18, top: 40, bottom: 34 },
    xAxis: { type: 'category', data: rows.map((row) => row.region) },
    yAxis: { type: 'value', name: '分钟' },
    series: [
      {
        name: '均值',
        type: 'bar',
        data: rows.map((row) => row.mean_min),
        itemStyle: { color: '#2457d6' },
      },
      {
        name: '中位数',
        type: 'bar',
        data: rows.map((row) => row.median_min),
        itemStyle: { color: '#9db8f5' },
      },
    ],
  }
})

const trendOption = computed(() => {
  if (!detail.value) return {}
  const rows = detail.value.trend
  return {
    tooltip: { trigger: 'axis' },
    legend: { data: ['HHI', 'CR10'] },
    grid: { left: 52, right: 62, top: 42, bottom: 40 },
    xAxis: {
      type: 'category',
      data: rows.map((row) => row.chart_date),
      axisLabel: { formatter: (value) => value.slice(5), hideOverlap: true },
    },
    yAxis: [
      { type: 'value', name: 'HHI', min: 50, max: 110 },
      { type: 'value', name: 'CR10', min: 0, max: 0.25, axisLabel: { formatter: (v) => `${(v * 100).toFixed(0)}%` } },
    ],
    series: [
      { name: 'HHI', type: 'line', showSymbol: false, data: rows.map((row) => row.hhi), smooth: false },
      {
        name: 'CR10',
        type: 'line',
        yAxisIndex: 1,
        showSymbol: false,
        data: rows.map((row) => row.cr10),
        smooth: false,
        lineStyle: { color: '#0f8f7e' },
        itemStyle: { color: '#0f8f7e' },
      },
    ],
  }
})

const topShowColumns = [
  { key: 'show_name', label: '节目' },
  { key: 'chart_rows', label: '榜单行', align: 'right' },
  { key: 'share_pct', label: '份额', align: 'right' },
]

async function loadDetail() {
  detailLoading.value = true
  try {
    detail.value = await api.market(selected.value)
  } catch (err) {
    error.value = err.message
  } finally {
    detailLoading.value = false
  }
}

async function load() {
  loading.value = true
  error.value = ''
  try {
    overview.value = await api.markets()
    if (markets.value.length && !markets.value.includes(selected.value)) {
      selected.value = markets.value[0]
    }
    await loadDetail()
  } catch (err) {
    error.value = err.message
  } finally {
    loading.value = false
  }
}

watch(selected, loadDetail)
onMounted(load)
</script>

<template>
  <main class="page">
    <div class="page-head">
      <div>
        <h1>市场对比</h1>
        <p>同日 Top200 重叠、节目集中度、时长与排名变化；全部为描述性统计，不做因果解释。</p>
      </div>
    </div>

    <ErrorBanner v-if="error" :message="error" />
    <LoadingBlock v-if="loading" />

    <template v-else-if="overview">
      <div class="grid two-col">
        <section class="card">
          <h2>节目集中度 HHI</h2>
          <EChart :option="hhiOption" height="330px" />
          <p class="small muted" style="margin-bottom: 0">{{ overview.notes.hhi }}</p>
        </section>
        <section class="card">
          <h2>同日榜单重叠 Jaccard</h2>
          <EChart :option="overlapOption" height="330px" />
          <p class="small muted" style="margin-bottom: 0">{{ overview.notes.overlap }}</p>
        </section>
      </div>

      <div class="grid two-col mt-16">
        <section class="card">
          <h2>排名变化构成</h2>
          <EChart :option="rankMoveOption" height="330px" />
          <p class="small muted" style="margin-bottom: 0">{{ overview.notes.rank_move }}</p>
        </section>
        <section class="card">
          <h2>时长：榜单行口径</h2>
          <EChart :option="durationOption" height="330px" />
          <p class="small muted" style="margin-bottom: 0">{{ overview.notes.duration }}</p>
        </section>
      </div>

      <div class="section-title">
        <h2>单市场详情</h2>
        <div class="rule"></div>
        <select v-model="selected" class="select" style="min-width: 120px">
          <option v-for="item in markets" :key="item" :value="item">{{ item }}</option>
        </select>
      </div>

      <LoadingBlock v-if="detailLoading" />
      <template v-else-if="detail">
        <div class="kpi-grid">
          <div class="kpi">
            <div class="label">市场-日 HHI 均值</div>
            <div class="value">{{ decimal(detail.concentration.mean_hhi, 1) }}</div>
            <div class="hint">全窗口 {{ decimal(detail.concentration.full_window_hhi, 1) }}</div>
          </div>
          <div class="kpi">
            <div class="label">CR10 均值</div>
            <div class="value">{{ percent(detail.concentration.mean_cr10, 1) }}</div>
            <div class="hint">前 10 节目份额</div>
          </div>
          <div class="kpi">
            <div class="label">时长中位数</div>
            <div class="value">{{ decimal(detail.duration.median_min, 1) }} 分</div>
            <div class="hint">榜单行口径</div>
          </div>
          <div class="kpi">
            <div class="label">NEW 记录</div>
            <div class="value">{{ number(detail.rank_move.new_n) }}</div>
            <div class="hint">含重新上榜</div>
          </div>
        </div>

        <section class="card mt-16">
          <h2>HHI 与 CR10 按日趋势</h2>
          <EChart :option="trendOption" height="340px" />
          <p class="small muted" style="margin-bottom: 0">
            缺档日期不补零、不插值，折线只在有数据的日期之间连接。
          </p>
        </section>

        <div class="grid two-col mt-16">
          <section class="card">
            <h2>{{ selected }} 市场 Top 节目</h2>
            <DataTable :columns="topShowColumns" :rows="detail.top_shows">
              <template #show_name="{ row }">{{ row.show_name || row.show_uri }}</template>
              <template #chart_rows="{ row }">{{ number(row.chart_rows) }}</template>
              <template #share_pct="{ row }">{{ number(row.share_pct, 1) }}%</template>
            </DataTable>
          </section>
          <section class="card">
            <h2>与 {{ selected }} 最相近的市场</h2>
            <DataTable
              :columns="[
                { key: 'pair', label: '市场对' },
                { key: 'mean_jaccard', label: '平均 Jaccard', align: 'right' },
                { key: 'max_jaccard', label: '最高', align: 'right' },
              ]"
              :rows="
                detail.overlap.map((row) => ({
                  pair: row.region_a === selected ? row.region_b : row.region_a,
                  mean_jaccard: row.mean_jaccard,
                  max_jaccard: row.max_jaccard,
                }))
              "
            >
              <template #mean_jaccard="{ row }">{{ decimal(row.mean_jaccard, 3) }}</template>
              <template #max_jaccard="{ row }">{{ decimal(row.max_jaccard, 3) }}</template>
            </DataTable>
          </section>
        </div>
      </template>
    </template>
  </main>
</template>
