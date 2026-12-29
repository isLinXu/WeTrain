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
byId('language').onclick = function () { this.hash = location.hash; };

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
