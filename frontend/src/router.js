import { createRouter, createWebHistory } from 'vue-router'

import OverviewView from './views/OverviewView.vue'
import ChartsView from './views/ChartsView.vue'
import MarketsView from './views/MarketsView.vue'
import EpisodeView from './views/EpisodeView.vue'
import TopicsView from './views/TopicsView.vue'
import TopicDetailView from './views/TopicDetailView.vue'
import EvaluationView from './views/EvaluationView.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'overview', component: OverviewView, meta: { title: '总览' } },
    { path: '/charts', name: 'charts', component: ChartsView, meta: { title: '榜单总览' } },
    { path: '/markets', name: 'markets', component: MarketsView, meta: { title: '市场对比' } },
    { path: '/episodes/:uri', name: 'episode', component: EpisodeView, meta: { title: '单集详情' } },
    { path: '/topics', name: 'topics', component: TopicsView, meta: { title: '主题分布' } },
    {
      path: '/topics/:model/:topicId',
      name: 'topic-detail',
      component: TopicDetailView,
      meta: { title: '主题详情' },
    },
    { path: '/evaluation', name: 'evaluation', component: EvaluationView, meta: { title: '实验评测' } },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
  scrollBehavior() {
    return { top: 0 }
  },
})

router.afterEach((to) => {
  document.title = `${to.meta.title || '播客系统'} · Spotify 播客分析`
})

export default router
