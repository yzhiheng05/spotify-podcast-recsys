<script setup>
defineProps({
  columns: { type: Array, required: true },
  rows: { type: Array, required: true },
  emptyText: { type: String, default: '暂无记录' },
})
</script>

<template>
  <div class="table-wrap">
    <table class="data">
      <thead>
        <tr>
          <th
            v-for="column in columns"
            :key="column.key"
            :class="{ num: column.align === 'right' }"
          >
            {{ column.label }}
          </th>
        </tr>
      </thead>
      <tbody>
        <tr v-if="rows.length === 0">
          <td :colspan="columns.length" class="muted">{{ emptyText }}</td>
        </tr>
        <tr v-for="(row, index) in rows" :key="row.id || index">
          <td
            v-for="column in columns"
            :key="column.key"
            :class="{ num: column.align === 'right' }"
          >
            <slot :name="column.key" :row="row" :value="row[column.key]">
              {{ row[column.key] ?? '—' }}
            </slot>
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
