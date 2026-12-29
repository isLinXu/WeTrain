const byId = id => document.getElementById(id);
const zh = new URLSearchParams(location.search).get('lang') === 'zh';
const local = (en, cn) => zh ? cn : en;
const suffix = local('', '.zh-CN');
if (zh) {
  document.documentElement.lang = 'zh-CN';
  document.title = 'WeTrain · 训练实验工具与运行时';
  document.querySelectorAll('[data-cn]').forEach(el => el.textContent = el.dataset.cn);
  byId('language').textContent = 'English';
  byId('language').lang = 'en';
  byId('language').href = '?lang=en';
  byId('mobile').srcset = 'assets/impact.mobile.zh-CN.svg';
  byId('impact').src = 'assets/impact.zh-CN.svg';
  byId('impact').alt = '第 8 步拦截错误标签导致的更新后，权重逐渐接近 2，验证均方误差从 2.957743 降至 0.005607。';
  byId('architecture-image').alt = '图 1 展示宿主框架、适配器、控制内核和可选 RLVR 插件。';
  document.querySelector('.brand').href = '?lang=zh';
}
const frameworks = {
  pytorch: local('Attach to the optimizer before training to track updates and gradient norms.',
                 '创建优化器后、训练开始前接入，跟踪更新次数和梯度范数。'),
  hf: local('Add this before trainer.train() to see the latest logged loss from Hugging Face Trainer.',
            '在 trainer.train() 前接入，查看 Hugging Face Trainer 最近一次记录的损失。'),
  trl: local('Attach before trainer.train() to inspect metrics logged by TRL’s SFTTrainer.',
             '在 trainer.train() 前接入，查看 TRL 的 SFTTrainer 记录的指标。'),
  lightning: local('Attach before trainer.fit() to track optimizer steps across accumulated batches.',
                   '在 trainer.fit() 前接入。梯度累积时，用 Lightning 的全局步数跟踪实际更新。'),
};
const examples = {
  pytorch: local('AdamW runs 24 steps. Replay flags step 8 for a gradient norm limit of 6.',
                 'AdamW 执行 24 步，回放时梯度范数上限为 6 的规则会标出第 8 步。'),
  hf: local('A tiny BERT classifier runs three updates and reports the last logged loss.',
            '小型 BERT 分类器完成 3 次更新，输出最近一次记录的损失。'),
  trl: local('Use Python 3.11+ for two SFTTrainer updates with a tiny GPT-2 and a local tokenizer.',
             '使用 Python 3.11+，SFTTrainer 用本地分词器和小型 GPT-2 完成 2 次更新。'),
  lightning: local('Lightning accumulates gradients over two batches per update. Six batches produce three updates.',
                   'Lightning 每两个批次累积一次梯度更新，6 个批次对应 3 次更新。'),
};
const protectTips = {
  pytorch: local('After creating the optimizer, add this before the first step.',
                 '创建优化器后，在第一次更新前加入下面两行。'),
  hf: local('Add this to your Hugging Face Trainer before trainer.train().',
            '创建 Hugging Face Trainer 后，在 trainer.train() 前接入。'),
  trl: local('Add this to your TRL SFTTrainer before trainer.train().',
             '创建 TRL SFTTrainer 后，在 trainer.train() 前接入。'),
  lightning: local('Add this to your Lightning Trainer before trainer.fit().',
                   '创建 Lightning Trainer 后，在 trainer.fit() 前接入。'),
};
const choices = byId('frameworks');
const modes = byId('modes');
const params = new URLSearchParams(location.search);
let protect = params.get('mode') !== 'attach';
let framework = [...choices.children].find(b => b.dataset.framework === params.get('framework')) || choices.firstElementChild;
choices.setAttribute('aria-label', local('Training framework', '训练框架'));
modes.setAttribute('aria-label', local('Training mode', '训练模式'));
document.querySelector('.recovery').setAttribute('aria-label', local('Learning rate relative to the trainer schedule', '相对每步原定学习率的比例'));

function updateCommand(id, text) {
  const code = byId(id);
  code.textContent = text;
  code.nextElementSibling.textContent = local('Copy', '复制');
}

const wideLayout = matchMedia('(min-width: 1001px)');
function placeTimeline() {
  const timeline = byId('guard-timeline');
  if (wideLayout.matches) {
    document.querySelector('.pitch .links').before(timeline);
  } else {
    byId('guard-info').prepend(timeline);
  }
}
wideLayout.addEventListener('change', placeTimeline);
placeTimeline();

function renderConnection() {
  const name = framework.dataset.framework;
  const extra = framework.dataset.extra || name;
  const target = name === 'pytorch' ? 'optimizer' : 'trainer';
  const mode = protect ? 'protect' : 'attach';
  for (const button of modes.children) button.setAttribute('aria-pressed', button.dataset.mode === mode);
  for (const button of choices.children) button.setAttribute('aria-pressed', button === framework);
  byId('monitor-info').hidden = protect;
  byId('guard-info').hidden = !protect;
  byId('guard-timeline').hidden = !protect;
  byId('attach-tip').textContent = (protect ? protectTips : frameworks)[name];
  if (protect) {
    updateCommand('attach-code', `import wetrain
guard = wetrain.protect(${target}, max_grad_norm=10.0, lr_factor=0.5)`);
  } else {
    updateCommand('attach-code', `import wetrain
monitor = wetrain.attach(${target})`);
  }
  const entry = `examples/${protect ? 'protect' : 'quickstart'}_${name}.py`;
  byId('example-trl').hidden = name !== 'trl';
  byId('example-tip').textContent = protect
    ? local('At step 2, compare skipping a NaN gradient with rolling back a corrupted AdamW moment in a separate run. Both protected runs retain 4 of 5 updates.',
            '在第 2 步分别注入两种故障。梯度出现 NaN 时跳步，更新后动量出现 Inf 时回滚。两次实验中，保护组都保留了 5 次尝试中的 4 次有效更新。')
    : examples[name];
  updateCommand('example-install', `python -m pip install "wetrain[${extra}]==0.1.4"`);
  updateCommand('example-run', `python ${entry}`);
  const example = byId('attach-example');
  example.href = 'https://github.com/isLinXu/WeTrain/blob/v0.1.4/' + entry;
  example.textContent = framework.textContent + local(' example source ↗', ' 示例源码 ↗');
  const url = new URL(byId('language').href);
  url.searchParams.set('mode', mode);
  url.searchParams.set('framework', name);
  byId('language').href = url;
}

function selectConnection() {
  renderConnection();
  if (location.protocol === 'file:') return;
  const url = new URL(location.href);
  url.searchParams.set('mode', protect ? 'protect' : 'attach');
  url.searchParams.set('framework', framework.dataset.framework);
  history.replaceState(history.state, '', url);
}

for (const button of choices.children) button.onclick = () => {
  framework = button;
  selectConnection();
};
for (const button of modes.children) button.onclick = () => {
  protect = button.dataset.mode === 'protect';
  selectConnection();
};
renderConnection();
byId('language').onclick = function () {
  const url = new URL(this.href);
  url.hash = location.hash;
  this.href = url;
};

document.querySelectorAll('.command button').forEach(button => {
  button.onclick = async () => {
    const code = button.previousElementSibling;
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = local('Copied', '已复制');
    } catch {
      window.getSelection().selectAllChildren(code);
      button.textContent = local('Selected', '已选中');
    }
    setTimeout(() => button.textContent = local('Copy', '复制'), 1500);
  };
});

const demos = [
  ['safety', local('Training safety', '训练安全'),
    local('Skipping the corrupted update at step 8 cuts validation MSE from 2.957743 to 0.005607.',
          '跳过第 8 步错误标签引发的更新，验证均方误差从 2.957743 降至 0.005607。')],
  ['distributed', local('Worker agreement', '进程协同'),
    local('Two simulated workers disagree once. A shared veto closes the final weight gap from 0.099501 to zero.',
          '两个模拟进程出现一次决策分歧。共享否决后，最终权重差从 0.099501 降至 0。')],
  ['recovery', local('Recovery', '检查点恢复'),
    local('Reject the faulty checkpoint at step 16 and resume from step 8. Match the restart weight in 16 updates instead of 24.',
          '拒绝第 16 步的异常检查点，从第 8 步恢复。用 16 次更新达到从头运行 24 次更新的相同权重。')],
  ['adaptive-lr', local('Adaptive learning rate', '自适应学习率'),
    local('A high fixed rate ends at loss 153.35. Both adaptive and hand-tuned rates bring loss below 10⁻¹².',
          '固定学习率过高时最终损失为 153.35。自适应和手动调优两种方案都将损失降至 10⁻¹² 以下。')],
  ['agent', local('Agent permissions', '智能体权限'),
    local('The policy blocks both out-of-bounds writes while allowing changes within budget.',
          '策略拦截了两次越界写入，允许预算内的变更。')],
  ['replay', local('Policy replay', '策略回放'),
    local('On the same recorded observations, a stricter policy first vetoes step 3 instead of step 5. Replay cannot predict a new training trajectory.',
          '在同一组历史观测上，更严格的策略将首次否决从第 5 步提前到第 3 步。回放无法预测新的训练轨迹。')]
];
const narrow = matchMedia('(max-width: 740px)');
let current = demos[0];
let terminal = false;
function render() {
  const [name, label, summary] = current;
  const chart = narrow.matches ? name + '.mobile' : name === 'safety' ? 'training-safety' : name;
  const path = 'assets/' + (terminal ? 'terminal/' + name + '.gif' : chart + suffix + '.svg');
  byId('summary').textContent = summary;
  byId('cmd').textContent = 'wetrain demo ' + name;
  byId('full').href = path;
  byId('preview').src = path;
  byId('preview').alt = label + ' · ' + byId(terminal ? 'terminal' : 'chart').textContent;
  byId('chart').setAttribute('aria-pressed', !terminal);
  byId('terminal').setAttribute('aria-pressed', terminal);
  [...byId('options').children].forEach((button, i) => button.setAttribute('aria-pressed', demos[i] === current));
}
demos.forEach(demo => {
  const button = document.createElement('button');
  button.textContent = demo[1];
  button.onclick = () => { current = demo; render(); };
  byId('options').append(button);
});
byId('chart').onclick = () => { terminal = false; render(); };
byId('terminal').onclick = () => { terminal = true; render(); };
narrow.addEventListener('change', render);
render();

document.querySelectorAll('[data-demo]').forEach(link => {
  link.onclick = () => {
    current = demos.find(([name]) => name === link.dataset.demo);
    terminal = false;
    render();
  };
});
