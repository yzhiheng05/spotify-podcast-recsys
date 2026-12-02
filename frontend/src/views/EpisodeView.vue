<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { api } from '../api/client'
import DataTable from '../components/DataTable.vue'
import EmptyState from '../components/EmptyState.vue'
import EChart from '../components/EChart.vue'
import ErrorBanner from '../components/ErrorBanner.vue'
import LoadingBlock from '../components/LoadingBlock.vue'
import { decimal, minutes, number, score } from '../utils/format'

const route = useRoute()
const detail = ref(null)
const similar = ref(null)
const similarLoading = ref(false)
const similarError = ref('')
const experimental = ref(null)
const experimentalLoading = ref(false)
const experimentalError = ref('')
const experimentalLoaded = ref(false)
const scheme = ref('A')
const loading = ref(true)
const error = ref('')

const episode = computed(() => detail.value?.episode || {})
const isSeed = computed(() => detail.value?.recommendation_status === 'frozen_seed')
const notRecommendable = computed(
  () => detail.value?.recommendation_status === 'not_recommendable',
)

const similarColumns = [
  { key: 'rank', label: '名次', align: 'right' },
  { key: 'candidate', label: '候选单集' },
  { key: 'explain', label: '相似原因' },
  { key: 'show_name', label: '节目' },
  { key: 'release_date', label: '发行日期' },
  { key: 'score', label: '相似度', align: 'right' },
]

const recColumns = [
  { key: 'rank', label: '名次', align: 'right' },
  { key: 'candidate', label: '候选单集' },
  { key: 'score', label: '余弦', align: 'right' },
  { key: 'scheme_mask', label: '方案' },
  { key: 'rel_student', label: '学生分', align: 'right' },
  { key: 'rel_reviewer', label: '复核分', align: 'right' },
]

function topicOption(model) {
  const block = detail.value?.topics?.[model]
  if (!block || !block.available) return {}
  const items = block.distribution
  return {
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (params) => {
        const item = items[params[0].dataIndex]
        return `${item.label}<br/>权重 ${decimal(item.weight, 4)}<br/>${item.top_terms || '—'}`
      },
    },
    grid: { left: 70, right: 24, top: 10, bottom: 24 },
    xAxis: { type: 'value', name: '权重' },
    yAxis: {
      type: 'category',
      data: items.map((item) => item.label),
      axisLabel: { fontSize: 11 },
    },
    series: [
      {
        type: 'bar',
        data: items.map((item) => item.weight),
        itemStyle: { color: model === 'lda' ? '#2457d6' : '#0f8f7e' },
      },
    ],
  }
}

const ldaOption = computed(() => topicOption('lda'))
const nmfOption = computed(() => topicOption('nmf'))

const historyOption = computed(() => {
  const items = detail.value?.chart_history?.items || []
  if (items.length === 0) return {}
  const dates = [...new Set(items.map((item) => item.chart_date))].sort()
  const regions = [...new Set(items.map((item) => item.region))].sort()
  const lookup = new Map()
  for (const item of items) {
    lookup.set(`${item.region}|${item.chart_date}`, item.rank)
  }
  return {
    tooltip: { trigger: 'axis' },
    legend: { data: regions },
    grid: { left: 48, right: 20, top: 44, bottom: 38 },
    xAxis: {
      type: 'category',
      data: dates,
      axisLabel: { formatter: (value) => value.slice(5), hideOverlap: true },
    },
    yAxis: { type: 'value', name: '名次', inverse: true, min: 1, max: 200 },
    series: regions.map((region) => ({
      name: region,
      type: 'line',
      showSymbol: false,
      connectNulls: false,
      data: dates.map((day) => lookup.get(`${region}|${day}`) ?? null),
    })),
  }
})

async function loadSimilar() {
  similarLoading.value = true
  similarError.value = ''
  similar.value = null
  try {
    similar.value = await api.similar(route.params.uri, 'A', 10)
  } catch (err) {
    similarError.value = err.message
  } finally {
    similarLoading.value = false
  }
}

async function ensureExperimental() {
  if (!isSeed.value || experimentalLoaded.value || experimentalLoading.value) return
  experimentalLoading.value = true
  experimentalError.value = ''
  try {
    experimental.value = await api.recommend(detail.value.frozen_seed.seed_id)
    experimentalLoaded.value = true
  } catch (err) {
    experimentalError.value = err.message
  } finally {
    experimentalLoading.value = false
  }
}

function onExperimentalToggle(event) {
  if (event.target.open) ensureExperimental()
}

async function load() {
  loading.value = true
  error.value = ''
  similar.value = null
  similarError.value = ''
  experimental.value = null
  experimentalLoaded.value = false
  try {
    detail.value = await api.episode(route.params.uri)
    if (detail.value.recommendation_status !== 'not_recommendable') {
      await loadSimilar()
    }
  } catch (err) {
    error.value = err.message
  } finally {
    loading.value = false
  }
}

watch(
  () => route.params.uri,
  () => load(),
)

onMounted(load)
</script>

<template>
  <main class="page">
    <div class="page-head">
      <div>
        <h1>单集详情与相似推荐</h1>
        <p>
          以一个播客为起点，按内容相似度推荐 Top10；10 个冻结种子另保留 A/B/C 实验评测。
        </p>
      </div>
      <RouterLink to="/charts" class="btn">返回榜单</RouterLink>
    </div>

    <ErrorBanner v-if="error" :message="error" />
    <LoadingBlock v-if="loading" />

    <template v-else-if="detail">
      <section class="card">
        <h2 style="margin-bottom: 4px">{{ episode.episode_name || episode.episode_uri }}</h2>
        <div class="small muted" style="margin-bottom: 10px">
          {{ episode.show_name || '—' }}
          <span v-if="episode.publisher"> · {{ episode.publisher }}</span>
        </div>
        <div class="metric-strip">
          <div class="item">
            <div class="k">发行日期</div>
            <div class="v" style="font-size: 16px">{{ episode.release_date || '—' }}</div>
          </div>
          <div class="item">
            <div class="k">时长</div>
            <div class="v" style="font-size: 16px">{{ minutes(episode.duration_min) }}</div>
          </div>
          <div class="item">
            <div class="k">在榜天数（市场-日）</div>
            <div class="v" style="font-size: 16px">{{ number(episode.n_dates) }}</div>
          </div>
          <div class="item">
            <div class="k">覆盖市场</div>
            <div class="v" style="font-size: 16px">{{ number(episode.n_regions) }}</div>
          </div>
          <div class="item">
            <div class="k">首次 / 末次在榜</div>
            <div class="v" style="font-size: 14px">
              {{ episode.first_seen || '—' }} / {{ episode.last_seen || '—' }}
            </div>
          </div>
        </div>
        <div style="margin-top: 14px">
          <div class="small muted" style="margin-bottom: 4px">清洗后简介</div>
          <p style="margin: 0; white-space: pre-wrap; color: #334155">
            {{ episode.description || '（清洗后简介为空；建模时仅使用标题）' }}
          </p>
          <p v-if="episode.description_truncated" class="small muted">
            简介过长，页面只展示前 6,000 个字符。
          </p>
        </div>
      </section>

      <div v-if="isSeed" class="notice mt-16">
        <strong>冻结种子</strong>
        <div class="small" style="margin-top: 4px">
          该单集是 10 个冻结种子之一；下方推荐来自冻结实验的方案 A Top10，参与过人工评测。
        </div>
        <div v-if="detail.frozen_seed" class="small" style="margin-top: 6px">
          种子 {{ detail.frozen_seed.seed_id }} · 市场 {{ detail.frozen_seed.region }} ·
          名次档 {{ detail.frozen_seed.rank_tier }} · 主导主题
          {{ detail.frozen_seed.dominant_topic_label }}（LDA 的 argmax，不是人工题材）
        </div>
      </div>

      <div v-else-if="notRecommendable" class="notice warn mt-16">
        <strong>不提供相似推荐</strong>
        <div class="small" style="margin-top: 4px">{{ detail.recommendation_message }}</div>
      </div>

      <div v-if="!notRecommendable" class="section-title">
        <h2>相似播客推荐</h2>
        <div class="rule"></div>
        <span
          v-if="similar && similar.available"
          class="badge"
          :class="similar.basis === 'frozen_seed' ? 'green' : 'amber'"
        >
          {{ similar.basis === 'frozen_seed' ? '冻结实验' : '演示' }}
        </span>
      </div>

      <section v-if="!notRecommendable" class="card">
        <LoadingBlock v-if="similarLoading" text="正在计算相似播客…" />
        <ErrorBanner v-else-if="similarError" :message="similarError" />
        <template v-else-if="similar && similar.available">
          <p class="small muted" style="margin-top: 0">{{ similar.message }}</p>
          <DataTable
            :columns="similarColumns"
            :rows="similar.items"
            empty-text="没有可展示的相似单集"
          >
            <template #rank="{ row }">{{ row.rank }}</template>
            <template #candidate="{ row }">
              <RouterLink :to="`/episodes/${encodeURIComponent(row.candidate_uri)}`">
                {{ row.episode_name || row.candidate_uri }}
              </RouterLink>
            </template>
            <template #explain="{ row }">
              <div
                v-if="row.explain && (row.explain.keywords?.length || row.explain.topics?.length)"
                class="explain-cell"
              >
                <div v-if="row.explain.keywords?.length" class="explain-terms">
                  <span v-for="kw in row.explain.keywords" :key="kw.term" class="badge">
                    {{ kw.term }}
                  </span>
                </div>
                <div v-if="row.explain.topics?.length" class="small muted">
                  {{ row.explain.topics.map((topic) => topic.label).join(' / ') }}
                </div>
              </div>
              <span v-else class="muted">—</span>
            </template>
            <template #score="{ row }">{{ score(row.score) }}</template>
          </DataTable>
          <p class="small muted" style="margin-bottom: 0">
            {{ similar.note }}
            <span v-if="similar.basis === 'computed_demo'">
              该结果未参与人工评测，不代表真实收听偏好。
            </span>
          </p>
          <p v-if="similar.available" class="small muted" style="margin-bottom: 0">
            {{ similar.explain_note }}
            词项为清洗、小写、词形还原后的模型词，不是原始标题词。
          </p>
        </template>
        <EmptyState
          v-else-if="similar"
          :title="similar.label || '不提供相似推荐'"
          :message="similar.message"
          tone="warn"
        />
      </section>

      <details
        v-if="isSeed"
        class="card exp-details mt-16"
        @toggle="onExperimentalToggle"
      >
        <summary>
          <strong>实验模式：A/B/C 三方案冻结推荐</strong>
          <span class="badge blue">含人工评分</span>
          <span class="small muted">展开后加载，仅供实验评测</span>
        </summary>
        <LoadingBlock v-if="experimentalLoading" text="正在加载冻结实验数据…" />
        <ErrorBanner v-else-if="experimentalError" :message="experimentalError" />
        <template v-else-if="experimental">
          <div class="tabs">
            <button
              v-for="item in ['A', 'B', 'C']"
              :key="item"
              class="tab"
              :class="{ active: scheme === item }"
              @click="scheme = item"
            >
              方案 {{ item }} · NDCG {{ decimal(experimental.evaluation[item].ndcg, 3) }}
            </button>
          </div>
          <div class="small muted" style="margin-bottom: 8px">
            方案 A = TF-IDF 词项；B = LDA 主题向量；C = NMF 主题向量。人工分数来自 297 对盲评，
            缺失时显示 —。该区域是实验口径，不属于产品推荐主流程。
          </div>
          <DataTable
            :columns="recColumns"
            :rows="experimental.items[scheme]"
            empty-text="该方案没有推荐记录"
          >
            <template #rank="{ row }">{{ row.rank }}</template>
            <template #candidate="{ row }">
              <RouterLink :to="`/episodes/${encodeURIComponent(row.candidate_uri)}`">
                {{ row.episode_name || row.candidate_uri }}
              </RouterLink>
              <div class="small muted">{{ row.show_name || '—' }}</div>
            </template>
            <template #score="{ row }">{{ score(row.score) }}</template>
            <template #scheme_mask="{ row }">
              <span class="badge blue">{{ row.scheme_mask }}</span>
            </template>
            <template #rel_student="{ row }">{{ row.rel_student ?? '—' }}</template>
            <template #rel_reviewer="{ row }">{{ row.rel_reviewer ?? '—' }}</template>
          </DataTable>
          <p class="small muted" style="margin-bottom: 0">{{ experimental.note }}</p>
        </template>
        <EmptyState
          v-else
          title="未加载到实验数据"
          message="该种子可能不在当前加载的 run_id 中。"
          tone="warn"
        />
      </details>

      <div class="grid two-col mt-16">
        <section class="card">
          <h2>LDA 主题分布（K=15）</h2>
          <EmptyState
            v-if="!detail.topics.lda.available"
            title="没有 LDA 主题权重"
            message="该单集未进入 59,183 条可推荐语料，或主题矩阵中没有非零权重。"
            tone="warn"
          />
          <template v-else>
            <EChart :option="ldaOption" height="430px" />
            <p class="small muted" style="margin-bottom: 0">
              主导主题 {{ detail.topics.lda.dominant.label }}；主题由词项分布给出，不等同于人工题材分类。
            </p>
          </template>
        </section>
        <section class="card">
          <h2>NMF 主题分布（K=20）</h2>
          <EmptyState
            v-if="!detail.topics.nmf.available"
            title="没有 NMF 主题权重"
            message="该单集未进入 59,183 条可推荐语料，或主题矩阵中没有非零权重。"
            tone="warn"
          />
          <template v-else>
            <EChart :option="nmfOption" height="430px" />
            <p class="small muted" style="margin-bottom: 0">
              主导主题 {{ detail.topics.nmf.dominant.label }}；NMF 主题含少量清洗残留词，解释时需注明。
            </p>
          </template>
        </section>
      </div>

      <section class="card mt-16">
        <h2>榜单历史</h2>
        <EmptyState
          v-if="detail.chart_history.items.length === 0"
          title="没有榜单历史"
          message="该单集在窗口内没有可用的榜单记录。"
          tone="warn"
        />
        <template v-else>
          <EChart :option="historyOption" height="360px" />
          <p class="small muted" style="margin-bottom: 0">
            纵轴名次越小越靠前（已反转）。缺档日期不连接；单集在 62,270 个去重单集中，
            共 {{ number(detail.chart_history.total) }} 条榜单记录。
            <span v-if="detail.chart_history.truncated">页面只展示前 2,000 条。</span>
          </p>
        </template>
      </section>
    </template>
  </main>
</template>
