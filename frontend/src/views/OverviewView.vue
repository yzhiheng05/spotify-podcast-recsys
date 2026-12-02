<script setup>
import { computed, onMounted, ref } from 'vue'
import { RouterLink } from 'vue-router'
import { api } from '../api/client'
import KpiCard from '../components/KpiCard.vue'
import LoadingBlock from '../components/LoadingBlock.vue'
import ErrorBanner from '../components/ErrorBanner.vue'
import { decimal, number, percent } from '../utils/format'

const overview = ref(null)
const seeds = ref([])
const loading = ref(true)
const error = ref('')

const counts = computed(() => overview.value?.counts || {})
const windowInfo = computed(() => overview.value?.window || {})
const ndcg = computed(() => overview.value?.evaluation_lite?.ndcg || {})

async function load() {
  loading.value = true
  error.value = ''
  try {
    const [overviewData, seedData] = await Promise.all([api.overview(), api.seeds()])
    overview.value = overviewData
    seeds.value = seedData.items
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
    <section class="hero">
      <h1>Spotify 播客榜单分析与内容推荐</h1>
      <p>
        选择一个播客，查看与它内容相似的 Top10 推荐。系统基于六个英语市场
        2025-10-11 至 2026-07-27 的每日 Top200 榜单快照，用 TF-IDF 内容表示计算相似度；
        TF-IDF / LDA / NMF 三方案对比放在“实验评测”页。榜单名次只表示榜内位置，
        不代表播放量或用户偏好。
      </p>
      <div class="hero-meta">
        <span>六市场：us / gb / ca / au / nz / ie</span>
        <span>有效日期 {{ windowInfo.dates || counts.dates }} 天</span>
        <span>冻结种子 {{ counts.frozen_seeds || 0 }} 个 · 盲评 {{ counts.eval_pairs || 0 }} 对</span>
      </div>
    </section>

    <LoadingBlock v-if="loading" />
    <ErrorBanner v-else-if="error" :message="error" />

    <template v-else-if="overview">
      <div class="kpi-grid">
        <KpiCard label="节目" :value="number(counts.shows)" hint="按 showUri 去重" />
        <KpiCard label="单集" :value="number(counts.episodes)" hint="窗口内榜单出现过的单集" />
        <KpiCard label="榜单记录" :value="number(counts.chart_rows)" hint="六市场 × 260 天 × 200 条" />
        <KpiCard
          label="有效日期"
          :value="`${number(counts.dates)} / ${number(windowInfo.calendar_days)}`"
          :hint="`缺档 ${number(windowInfo.missing_dates)} 天，不插值`"
        />
        <KpiCard label="宽口径英文单集" :value="number(counts.english_episodes)" hint="任一语言标签为 en / en-*" />
        <KpiCard label="可推荐单集" :value="number(counts.recommendable_episodes)" hint="进入阶段 3 语料" />
        <KpiCard label="冻结种子" :value="number(counts.frozen_seeds)" hint="10 个种子，名次分层抽样" />
        <KpiCard label="盲评候选对" :value="number(counts.eval_pairs)" hint="三方案 Top10 去重后" />
      </div>

      <section class="card mt-16" style="border-color: #b8ccff">
        <h2>内容相似推荐</h2>
        <p class="small muted" style="margin-top: -4px">
          从榜单里选任意一期节目，单集页会按标题与简介的内容相似度给出 Top10。
          普通单集的结果标注为“演示推荐，未参与人工评测”；10 个冻结种子另保留人工评分。
        </p>
        <div class="controls" style="margin-bottom: 0">
          <RouterLink class="btn primary" to="/charts">从榜单选择一期节目 →</RouterLink>
          <span class="small muted">也可以从下方任一种子开始。</span>
        </div>
      </section>

      <div class="grid two-col mt-16">
        <section class="card">
          <h2>实验评测：三方案正式指标</h2>
          <p class="muted small" style="margin-top: -6px">
            第 3 轮学生评分为主结果；NDCG@10 的候选池仅由该种子已评分候选构成。
          </p>
          <div class="metric-strip">
            <div v-for="scheme in ['A', 'B', 'C']" :key="scheme" class="item">
              <div class="k">方案 {{ scheme }} · NDCG@10</div>
              <div class="v">{{ decimal(ndcg[scheme], 3) }}</div>
              <div class="k">P@10 {{ decimal(overview.evaluation_lite.p10[scheme], 3) }}</div>
            </div>
          </div>
          <p class="small muted" style="margin-bottom: 0">
            A = TF-IDF 词项，B = LDA 主题向量，C = NMF 主题向量；覆盖率
            {{ percent(overview.evaluation_lite.coverage?.A, 3) }}（三方案相同）。
            结论限于 10 个种子的抽样范围。
          </p>
        </section>

        <section class="card">
          <h2>数据边界</h2>
          <ul class="small" style="margin: 0; padding-left: 18px; color: #334155">
            <li>榜单是截断的 Top200 快照，不含 200 名之后的内容。</li>
            <li>缺档日期不插值、不补零，也不视为“下榜”。</li>
            <li>不使用用户标识、点击、播放、收藏等行为数据。</li>
            <li>主题只称“模型主题”，不是人工核实的题材标签。</li>
            <li>人工评分只覆盖抽样候选对，不代表真实点击或收听。</li>
          </ul>
        </section>
      </div>

      <div class="section-title">
        <h2>从一个单集开始</h2>
        <div class="rule"></div>
        <span class="badge blue">{{ seeds.length }} 个评测种子</span>
      </div>
      <p class="small muted" style="margin-top: -4px">
        点击任意单集即可查看相似推荐。这 10 个同时是冻结评测种子，保留 A/B/C 实验数据。
      </p>
      <div class="seed-grid">
        <RouterLink
          v-for="seed in seeds"
          :key="seed.seed_id"
          class="seed-item"
          :to="`/episodes/${encodeURIComponent(seed.episode_uri)}`"
        >
          <div>
            <span class="seed-id">{{ seed.seed_id }}</span>
            <span class="badge">{{ seed.region }}</span>
            <span class="badge">{{ seed.rank_tier }}</span>
            <span class="badge green">{{ seed.dominant_topic_label }}</span>
          </div>
          <div class="seed-title">{{ seed.episode_name || seed.episode_uri }}</div>
          <div class="seed-meta">{{ seed.show_name || '—' }} · 最佳名次 {{ seed.best_rank }}</div>
        </RouterLink>
      </div>

      <div class="section-title">
        <h2>浏览入口</h2>
        <div class="rule"></div>
      </div>
      <div class="nav-cards">
        <RouterLink class="nav-card" to="/charts">
          <div class="title">榜单总览 →</div>
          <div class="desc">按日期与市场查看 Top200，缺档日期显式提示。</div>
        </RouterLink>
        <RouterLink class="nav-card" to="/markets">
          <div class="title">市场对比 →</div>
          <div class="desc">Jaccard 重叠、HHI/CR10、时长与排名变化。</div>
        </RouterLink>
        <RouterLink class="nav-card" to="/topics">
          <div class="title">主题分布 →</div>
          <div class="desc">LDA K=15 与 NMF K=20 的主题词与代表单集。</div>
        </RouterLink>
        <RouterLink class="nav-card" to="/evaluation">
          <div class="title">实验评测（A/B/C）→</div>
          <div class="desc">冻结种子的 P@10、NDCG@10、覆盖率、多样性与逐种子结果。</div>
        </RouterLink>
      </div>
    </template>
  </main>
</template>
