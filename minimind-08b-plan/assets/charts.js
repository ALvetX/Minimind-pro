(function() {
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim();
  var accent2 = style.getPropertyValue('--accent2').trim();
  var ink = style.getPropertyValue('--ink').trim();
  var muted = style.getPropertyValue('--muted').trim();
  var rule = style.getPropertyValue('--rule').trim();
  var bg2 = style.getPropertyValue('--bg2').trim();

  // --- Chart 1: Pretrain Data Mix (v5.0, 220B tokens, 11 类子集) ---
  var chart1 = echarts.init(document.getElementById('chart-data-mix'), null, { renderer: 'svg' });
  chart1.setOption({
    animation: false,
    tooltip: { trigger: 'item', appendToBody: true, formatter: '{b}: {c}B tokens ({d}%)' },
    legend: { bottom: 0, left: 'center', textStyle: { color: muted, fontSize: 11 } },
    series: [{
      type: 'pie',
      radius: ['38%', '65%'],
      center: ['50%', '42%'],
      avoidLabelOverlap: true,
      itemStyle: { borderColor: bg2, borderWidth: 2 },
      label: { show: true, formatter: '{b}\n{d}%', color: ink, fontSize: 10 },
      data: [
        { value: 45, name: 'swift/chinese-c4 (streaming)', itemStyle: { color: accent } },
        { value: 35, name: 'chinese-fineweb-edu-v2', itemStyle: { color: '#0d9488' } },
        { value: 40, name: 'FineWeb-Edu 子集', itemStyle: { color: accent2 } },
        { value: 12, name: 'OpenSeek-10B (含CoT)', itemStyle: { color: '#059669' } },
        { value: 8, name: 'Wikipedia zh+en', itemStyle: { color: '#ca8a04' } },
        { value: 10, name: '多语言 (mC4/CC100)', itemStyle: { color: '#7c3aed' } },
        { value: 10, name: 'python-edu + Stack-Edu', itemStyle: { color: '#e11d48' } },
        { value: 25, name: 'cosmopedia-v2 (合成)', itemStyle: { color: '#f97316' } },
        { value: 10, name: '数学 (NuminaMath/OpenMath)', itemStyle: { color: '#0891b2' } },
        { value: 15, name: 'CoT 推理 (教师合成·双模式)', itemStyle: { color: '#4f46e5' } },
        { value: 10, name: '长上下文重采样 (≥8192)', itemStyle: { color: '#84cc16' } }
      ]
    }]
  });
  window.addEventListener('resize', function() { chart1.resize(); });

  // --- Chart 2: VRAM Requirements (0.8B MoE, MuonClip) ---
  var chart2 = echarts.init(document.getElementById('chart-vram'), null, { renderer: 'svg' });
  chart2.setOption({
    animation: false,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      appendToBody: true,
      formatter: function(params) {
        var total = 0;
        params.forEach(function(p) { total += p.value; });
        return params[0].name + '<br/>' +
          params.map(function(p) { return p.marker + p.seriesName + ': ' + p.value + ' GB'; }).join('<br/>') +
          '<br/>总计: ' + total.toFixed(1) + ' GB';
      }
    },
    legend: { bottom: 0, textStyle: { color: muted, fontSize: 12 } },
    grid: { left: '8%', right: '5%', top: '10%', bottom: '18%' },
    xAxis: {
      type: 'category',
      data: ['全参数\n(bf16,MuonClip)', '全参数\n+检查点', 'ZeRO-1/DP8\n(8卡A100)', 'LoRA\n(bf16)', 'QLoRA\n(4bit)'],
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: muted, fontSize: 10, rotate: 0 }
    },
    yAxis: {
      type: 'value',
      name: '显存(GB)',
      nameTextStyle: { color: muted },
      axisLabel: { color: muted },
      splitLine: { lineStyle: { color: rule, type: 'dashed' } }
    },
    series: [
      {
        name: '模型状态',
        type: 'bar',
        stack: 'total',
        data: [9.9, 9.9, 2, 1.5, 0.5],
        itemStyle: { color: accent },
        label: { show: true, position: 'inside', formatter: '{c}', color: '#fff', fontSize: 11, fontWeight: 600 }
      },
      {
        name: '激活值',
        type: 'bar',
        stack: 'total',
        data: [6, 3, 1, 3.5, 2.5],
        itemStyle: { color: accent2 },
        label: {
          show: true,
          formatter: function(params) {
            var total = params.value;
            var modelStates = [9.9, 9.9, 2, 1.5, 0.5];
            return (total + modelStates[params.dataIndex]).toFixed(1) + ' GB';
          },
          color: ink, fontSize: 11, fontWeight: 600, position: 'top'
        }
      }
    ]
  });
  window.addEventListener('resize', function() { chart2.resize(); });

  // --- Chart 3: 0.8B MoE Parameter Allocation (总 826M) ---
  var chart3 = echarts.init(document.getElementById('chart-params'), null, { renderer: 'svg' });
  chart3.setOption({
    animation: false,
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, appendToBody: true, formatter: '{b}: {c}M' },
    grid: { left: '14%', right: '12%', top: '8%', bottom: '12%' },
    xAxis: {
      type: 'value',
      name: '参数量(M)',
      nameTextStyle: { color: muted },
      axisLabel: { color: muted },
      splitLine: { lineStyle: { color: rule, type: 'dashed' } }
    },
    yAxis: {
      type: 'category',
      data: ['AttnRes+Norms', 'MLA注意力\n(6层)', 'KDA注意力\n(18层)', 'Embedding\n(tied, 96K词表)', 'LatentMoE FFN\n(24层 × 9专家)'],
      axisLine: { lineStyle: { color: rule } },
      axisLabel: { color: ink, fontSize: 11 }
    },
    series: [{
      type: 'bar',
      data: [
        { value: 2.0, itemStyle: { color: '#e11d48' } },
        { value: 22.6, itemStyle: { color: accent2 } },
        { value: 147.6, itemStyle: { color: accent } },
        { value: 122.9, itemStyle: { color: '#7c3aed' } },
        { value: 530.9, itemStyle: { color: '#059669' } }
      ],
      barWidth: '55%',
      label: { show: true, position: 'right', formatter: '{c}M', color: ink, fontSize: 11, fontWeight: 600 }
    }]
  });
  window.addEventListener('resize', function() { chart3.resize(); });

  // --- Chart 4: 稀疏化收益 - 总参数 vs 激活参数 (激活率 57%) ---
  var elActive = document.getElementById('chart-active-params');
  if (elActive) {
    var chart4 = echarts.init(elActive, null, { renderer: 'svg' });
    chart4.setOption({
      animation: false,
      tooltip: { trigger: 'item', appendToBody: true, formatter: '{b}: {c}M ({d}%)' },
      legend: { bottom: 0, textStyle: { color: muted, fontSize: 12 } },
      series: [{
        type: 'pie',
        radius: ['45%', '70%'],
        center: ['50%', '44%'],
        itemStyle: { borderColor: bg2, borderWidth: 2 },
        label: { show: true, formatter: '{b}\n{c}M ({d}%)', color: ink, fontSize: 11 },
        data: [
          { value: 473, name: '每 token 激活参数', itemStyle: { color: accent } },
          { value: 353, name: '未激活专家参数', itemStyle: { color: '#94a3b8' } }
        ]
      }]
    });
    window.addEventListener('resize', function() { chart4.resize(); });
  }

  // --- Chart 5: Benchmark Target (Qwen3.5-0.8B 双模式 vs 本项目冲刺目标) ---
  var elBench = document.getElementById('chart-benchmark-target');
  if (elBench) {
    var chart5 = echarts.init(elBench, null, { renderer: 'svg' });
    chart5.setOption({
      animation: false,
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, appendToBody: true },
      legend: { bottom: 0, textStyle: { color: muted, fontSize: 12 } },
      grid: { left: '8%', right: '5%', top: '10%', bottom: '18%' },
      xAxis: {
        type: 'category',
        data: ['C-Eval', 'MMLU-Redux', 'MMLU-Pro', 'IFEval', 'SuperGPQA', 'MMMLU'],
        axisLine: { lineStyle: { color: rule } },
        axisLabel: { color: muted, fontSize: 10 }
      },
      yAxis: {
        type: 'value',
        name: '得分',
        nameTextStyle: { color: muted },
        axisLabel: { color: muted },
        splitLine: { lineStyle: { color: rule, type: 'dashed' } }
      },
      series: [
        {
          name: 'Qwen3.5-0.8B 非思考',
          type: 'bar',
          data: [46.4, 48.5, 29.7, 52.1, 16.9, 34.1],
          itemStyle: { color: muted }
        },
        {
          name: 'Qwen3.5-0.8B 思考',
          type: 'bar',
          data: [50.5, 59.5, 42.3, 44.0, 21.3, 44.3],
          itemStyle: { color: accent2 }
        },
        {
          name: 'Minimind-0.8B-MoE 冲刺目标',
          type: 'bar',
          data: [47, 49, 28, 50, 15, 28],
          itemStyle: { color: accent },
          label: { show: true, position: 'top', formatter: '{c}', color: accent, fontSize: 10, fontWeight: 600 }
        }
      ]
    });
    window.addEventListener('resize', function() { chart5.resize(); });
  }

  // --- Chart 6: Training Timeline Resource (0.8B MoE vs 原 0.8B Dense 对比) ---
  var elTimeline = document.getElementById('chart-timeline-res');
  if (elTimeline) {
    var chart6 = echarts.init(elTimeline, null, { renderer: 'svg' });
    chart6.setOption({
      animation: false,
      tooltip: {
        trigger: 'axis',
        appendToBody: true,
        formatter: function(params) {
          var html = params[0].name.replace('\n', ' ') + '<br/>';
          params.forEach(function(p) {
            html += p.marker + p.seriesName + ': ' + p.value + ' GPU小时<br/>';
          });
          return html;
        }
      },
      legend: { bottom: 0, textStyle: { color: muted, fontSize: 12 } },
      grid: { left: '8%', right: '5%', top: '10%', bottom: '18%' },
      xAxis: {
        type: 'category',
        boundaryGap: false,
        data: ['预训练\n阶段1', '预训练\n阶段2', 'SFT\n(双模式)', '后训练\n(DPO+GRPO+MOPD)', '评测\n(双模式)'],
        axisLine: { lineStyle: { color: rule } },
        axisLabel: { color: muted, fontSize: 10 }
      },
      yAxis: [
        {
          type: 'value',
          name: 'GPU小时',
          nameTextStyle: { color: muted },
          axisLabel: { color: muted },
          splitLine: { lineStyle: { color: rule, type: 'dashed' } }
        }
      ],
      series: [
        {
          name: '0.8B MoE (v5.0)',
          type: 'line',
          smooth: true,
          data: [110, 41, 18, 30, 12],
          itemStyle: { color: accent },
          lineStyle: { width: 3 },
          areaStyle: { color: accent + '22' },
          label: { show: true, formatter: '{c}', color: accent, fontSize: 11, fontWeight: 600, position: 'top' }
        },
        {
          name: '原 0.8B Dense (v4.0)',
          type: 'line',
          smooth: true,
          data: [115, 28, 15, 25, 10],
          itemStyle: { color: muted },
          lineStyle: { width: 2, type: 'dashed' },
          areaStyle: { opacity: 0 }
        }
      ]
    });
    window.addEventListener('resize', function() { chart6.resize(); });
  }
})();
