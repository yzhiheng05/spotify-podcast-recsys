<script setup>
import { computed, onMounted, ref } from 'vue'
import { api } from '../api/client'
import DataTable from '../components/DataTable.vue'
import EmptyState from '../components/EmptyState.vue'
import EChart from '../components/EChart.vue'
import ErrorBanner from '../components/ErrorBanner.vue'
import LoadingBlock from '../components/LoadingBlock.vue'
import { decimal, number, percent } from '../utils/format'

const evaluation = ref(null)
const loading = ref(true)
const error = ref('')

const schemes = computed(() => (evaluation.value?.found ? evaluation.value.schemes : {}))

const rounds = computed(() => {
  const raw = evaluation.value?.stability || {}
  return Object.keys(raw).sort()
})

const stabilityOption = computed(() => {
  if (!evaluation.value?.found) return {}
  const data = evaluation.value.stability
  return {
    tooltip: { trigger: 'axis' },
    legend: { data: ['A', 'B', 'C'] },
    grid: { left: 52, right: 20, top: 42, bottom: 34 },
    xAxis: { type: 'category', data: rounds.value },
    yAxis: { type: 'value', name: 'NDCG@10', min: 0, max: 1 },
    series: ['A', 'B', 'C'].map((scheme) => ({
      name: scheme,
      type: 'line',
      data: rounds.value.map((round) => data[round]?.[scheme]?.ndcg ?? null),
      symbolSize: 7,
    })),
  }
})

const perSeedColumns = [
  { key: 'scheme', label: '方案' },
  { key: 'seed_id', label: '种子' },
  { key: 'n_scored', label: '评分数', align: 'right' },
  { key: 'p10', label: 'P@10', align: 'right' },
  { key: 'ndcg', label: 'NDCG@10', align: 'right' },
  { key: 'diversity', label: '多样性', align: 'right' },
  { key: 'rel_counts', label: '0/1/2', align: 'right' },
]

const perSeedRows = computed(() =>
  (evaluation.value?.per_seed || []).map((row, index) => ({
    ...row,
    id: `${row.scheme}-${row.seed_id}-${index}`,
    rel_counts: `${row.rel_0}/${row.rel_1}/${row.rel_2}`,
  })),
)

async function load() {
  loading.value = true
  error.value = ''
  try {
    evaluation.value = await api.evaluation()
  } catch (err) {
    error.value = err.message
  } finally {
    loading.value = false
  }
}

onMounted(load)
</script>

<template>
  <main class="page">
    <div class="page-head">
      <div>
        <h1>实验评测：A/B/C 方案对比</h1>
        <p>
          本页是冻结实验口径，与单集页的产品推荐分开展示。正式结果为第 3 轮学生评分
          （297 对）；NDCG@10 的理想排序只由该种子已评分候选构成，复核分仅作敏感性分析。
        </p>
      </div>
      <span v-if="evaluation?.found" class="badge blue">10 个种子 · {{ evaluation.meta.n_pairs }} 对</span>
    </div>

    <ErrorBanner v-if="error" :message="error" />
    <LoadingBlock v-if="loading" />

    <template v-else-if="evaluation">
      <EmptyState
        v-if="!evaluation.found"
        title="尚未装载评测数据"
        :message="evaluation.message"
        tone="warn"
      />

      <template v-else>
        <div class="grid three-col">
          <section v-for="scheme in ['A', 'B', 'C']" :key="scheme" class="card">
            <h2>
              方案 {{ scheme }}
              <span class="badge" :class="scheme === 'A' ? 'green' : ''">
                {{ scheme === 'A' ? 'TF-IDF' : scheme === 'B' ? 'LDA' : 'NMF' }}
              </span>
            </h2>
            <div class="metric-strip">
              <div class="item">
                <div class="k">P@10</div>
                <div class="v">{{ decimal(schemes[scheme].p10_mean, 3) }}</div>
              </div>
              <div class="item">
                <div class="k">NDCG@10</div>
                <div class="v">{{ decimal(schemes[scheme].ndcg_mean, 3) }}</div>
              </div>
              <div class="item">
                <div class="k">多样性</div>
                <div class="v">{{ decimal(schemes[scheme].diversity_mean, 3) }}</div>
              </div>
              <div class="item">
                <div class="k">覆盖率</div>
                <div class="v">{{ percent(schemes[scheme].coverage, 3) }}</div>
              </div>
            </div>
            <p class="small muted" style="margin-bottom: 0">
              0/1/2 计数：{{ schemes[scheme].counts['0'] }} /
              {{ schemes[scheme].counts['1'] }} / {{ schemes[scheme].counts['2'] }}；
              缺失 NDCG {{ number(schemes[scheme].ndcg_missing) }} 个。
            </p>
          </section>
        </div>

        <div class="grid two-col mt-16">
          <section class="card">
            <h2>三轮评分的 NDCG@10</h2>
            <EChart :option="stabilityOption" height="320px" />
            <p class="small muted" style="margin-bottom: 0">
              R1/R2/R3 为同一流程的多次评分记录。NDCG 排序三轮一致（A 最高），
              但 B 与 C 的相对次序不稳定，不对二者排序下结论。
            </p>
          </section>
          <section class="card">
            <h2>评分一致性</h2>
            <div class="metric-strip">
              <div class="item">
                <div class="k">共同评分数</div>
                <div class="v">{{ number(evaluation.agreement?.n_overlap) }}</div>
              </div>
              <div class="item">
                <div class="k">完全一致率</div>
                <div class="v">{{ percent(evaluation.agreement?.exact_rate, 1) }}</div>
              </div>
              <div class="item">
                <div class="k">Cohen's κ</div>
                <div class="v">{{ decimal(evaluation.agreement?.kappa, 3) }}</div>
              </div>
            </div>
            <p class="small muted" style="margin-bottom: 0">
              κ = 0.361 属于 fair 区间，反映评分人对“同一事件 / 同一大话题”边界的理解差异。
              评分为 0/1/2 三档，只看标题与简介；评分时使用机器翻译辅助理解英文文本，
              判定由评分人作出。
            </p>
          </section>
        </div>

        <section class="card mt-16">
          <h2>逐种子指标</h2>
          <DataTable :columns="perSeedColumns" :rows="perSeedRows">
            <template #p10="{ row }">{{ decimal(row.p10, 3) }}</template>
            <template #ndcg="{ row }">{{ decimal(row.ndcg, 3) }}</template>
            <template #diversity="{ row }">{{ decimal(row.diversity, 3) }}</template>
          </DataTable>
        </section>

        <section class="card mt-16" style="border-style: dashed">
          <h2>复核分敏感性分析（非主结果）</h2>
          <div class="metric-strip">
            <div v-for="scheme in ['A', 'B', 'C']" :key="scheme" class="item">
              <div class="k">方案 {{ scheme }} · 复核 NDCG@10</div>
              <div class="v">
                {{ decimal(evaluation.reviewer_only.schemes[scheme].ndcg_mean, 3) }}
              </div>
              <div class="k">P@10 {{ decimal(evaluation.reviewer_only.schemes[scheme].p10_mean, 3) }}</div>
            </div>
          </div>
          <p class="small muted" style="margin-bottom: 0">
            {{ evaluation.reviewer_only.note }} 复核分单独重算时 A &gt; C &gt; B，
            与正式结果的 A &gt; B &gt; C 在 B/C 上不同；论文不对 B 与 C 的排序下结论。
          </p>
        </section>

        <section class="card mt-16">
          <h2>口径与来源</h2>
          <div class="small" style="color: #334155; line-height: 1.8">
            <div>正式评分文件：{{ evaluation.meta.primary_source }}</div>
            <div>复核评分文件：{{ evaluation.meta.reviewer_source }}</div>
            <div>候选池 N = {{ number(evaluation.meta.n_pool) }}；种子 {{ evaluation.meta.n_seeds }} 个；评分对 {{ evaluation.meta.n_pairs }} 对。</div>
            <div>随机种子 {{ evaluation.meta.random_state }}；run_id {{ evaluation.run_id }}。</div>
            <div>覆盖率 = 三方案 Top10 并集 / N；只说明触及多少候选，不代表质量。</div>
            <div>结论限于 10 个种子的抽样范围，不写“显著优于”。</div>
          </div>
        </section>
      </template>
    </template>
  </main>
</template>
