# -*- coding: utf-8 -*-
"""
斩击豆腐 RL 环境驱动（Python 端）
--------------------------------
架构：
  - 游戏跑在本地镜像页面里（打补丁的 bundle 暴露 window.ZT）
  - 特征提取 + 策略前向在页面内 JS 执行（js_features.js 注入）
  - 一局 rollout 在页面内一次跑完（~10ms，8.8万 tick/秒）
  - 轨迹用 Float32 base64 打包回传，Python 端只做训练更新（T4 GPU）
"""
import json
import base64
import struct
import urllib.request

import numpy as np
import websocket

CDP = 'http://localhost:29229/json'

def set_cdp(port):
    global CDP
    CDP = 'http://localhost:%d/json' % port
MIRROR_PORT = 8378


def connect():
    """连上镜像页面的 CDP websocket"""
    tabs = json.load(urllib.request.urlopen(CDP))
    cand = [x for x in tabs if str(MIRROR_PORT) in x.get('url', '') and '#spec' not in x.get('url', '')]
    if not cand:
        raise RuntimeError('镜像页面没开：google-chrome http://localhost:%d/index.html' % MIRROR_PORT)
    ws = websocket.create_connection(cand[0]['webSocketDebuggerUrl'], timeout=120, suppress_origin=True)
    return ws


def connect_all(max_n=8, tag=None):
    """连上镜像标签页（多开并行采样：每个标签页是独立渲染进程，真并行）
    tag 不为空时只领 URL 带 #tag 前缀标记的标签页——单 Chrome 多实验池化：
    比如 #A1 #A2 分给实验A、#B1 分给实验B，动态改标记即可重新分配算力"""
    tabs = json.load(urllib.request.urlopen(CDP))
    cand = [x for x in tabs if str(MIRROR_PORT) in x.get('url', '') and '#spec' not in x.get('url', '')]
    if tag:
        tagged = [x for x in cand if ('#' + tag) in x.get('url', '')]
        if tagged:
            cand = tagged
    cand = cand[:max_n]
    envs = []
    import time as _t
    for t in cand:
        try:
            ws = websocket.create_connection(t['webSocketDebuggerUrl'], timeout=120, suppress_origin=True)
            e = TofuEnv(ws)
            ok = False
            for _ in range(20):  # 等页面加载（ZT 出现才算好标签）
                try:
                    if e.ev('typeof window.ZT') == 'object':
                        ok = True
                        break
                except Exception:
                    pass
                _t.sleep(0.5)
            if ok:
                envs.append(e)
            else:
                ws.close()
        except Exception:
            pass
    return envs


class TofuEnv:
    def __init__(self, ws):
        self.ws = ws
        self._id = 0

    def ev(self, expr, timeout=120):
        """在页面里执行 JS 并取回返回值"""
        self._id += 1
        mid = self._id
        self.ws.send(json.dumps({
            'id': mid, 'method': 'Runtime.evaluate',
            'params': {'expression': expr, 'returnByValue': True, 'awaitPromise': True}
        }))
        while True:
            m = json.loads(self.ws.recv())
            if m.get('id') == mid:
                if 'error' in m:
                    raise RuntimeError(str(m['error']))
                res = m.get('result', {})
                if 'exceptionDetails' in res:
                    raise RuntimeError(json.dumps(res['exceptionDetails'])[:500])
                return res.get('result', {}).get('value')

    def inject_features(self, path='rl/js_features.js'):
        """注入/热更新特征提取和策略前向代码"""
        src = open(path, encoding='utf-8').read()
        self.ev(src)
        return self.ev('window.ZTF.DIM')

    def enter_train_mode(self):
        """禁止 RAF 自动步进（训练期间由我们驱动）"""
        self.ev('window.__ztrain=true; 1')

    @staticmethod
    def pack_weights(w1, b1, w2, b2, w3, b3):
        """PyTorch 权重 -> JS 扁平布局
        torch Linear 权重形状 [out,in]；JS 端用 x[i]*w[i*H+j] 行主序 [in,out]，需转置"""
        flat = []
        flat += w1.detach().cpu().numpy().T.flatten().tolist()   # [D,H]
        flat += b1.detach().cpu().numpy().tolist()
        flat += w2.detach().cpu().numpy().T.flatten().tolist()   # [H,H]
        flat += b2.detach().cpu().numpy().tolist()
        flat += w3.detach().cpu().numpy().T.flatten().tolist()   # [H,3]
        flat += b3.detach().cpu().numpy().tolist()
        return flat

    def rollout_batch(self, weights_flat, n_episodes=8, temp=1.0, seed=None, death=1.0, dodge=0.3, utilk=0.0, curr=False, prog=False, kskip=5, latency=0):
        """在页面内批量跑 n 局，返回轨迹列表（压缩传输）
        每局: {states: [T,DIM] float32, actions: [T], rewards: [T], meta}"""
        expr = '''(()=>{
const CFG = %s;
const net = ZTP.make(CFG.weights);
const K = CFG.K;   // frame-skip：每个动作持续 K 帧（12Hz 决策，接近人类反应频率）
const util = (x) => CFG.utilk > 0 ? Math.exp(CFG.utilk * x) / Math.exp(CFG.utilk) : x;  // 指数效用或线性
const out = [];
for (let ep = 0; ep < CFG.n; ep++) {
  // 课程学习：curr=true 时每局随机抽一个起始 zone（终盘也能吃满训练信号）
  // zone 加权抽样：终盘 zone4/5 是失血重灾区（遥测实测占七成），加大训练暴露
  const ZW = [0.5, 1, 1, 1, 2.5, 4];  // zone0-5 权重
  const zcum = ZW.reduce((a, w) => { a.push((a[a.length-1] || 0) + w); return a; }, []);
  const zr = Math.random() * zcum[5];
  let zstart = 0;
  if (CFG.curr) { while (zstart < 5 && zcum[zstart] < zr) zstart++; }
  ZT.start(CFG.seed, zstart);
  let leftNow = 1.0;   // 剩余完整度比例跟踪（10000 单位 = 1.0）
  const delayQ = [];   // 动作延迟线队列
  const states = [], actions = [], rewards = [], dmgs = [];
  let done = false, win = false, steps = 0;
  while (!done && steps < 3700) {
    const r = ZT.raw();
    if (r.over) break;
    const feat = ZTF.feat(r);
    const smp = ZTP.sample(net, feat, CFG.temp);
    const act = smp.act, dir = act - 1;
    // —— 执行 K 帧，累积奖励（同一动作持续按住，避免逐帧抽搐）——
    let rew = 0, fin = false, dmgStep = 0;
    for (let k = 0; k < K; k++) {
      // 动作延迟线：CFG.latency>0 时动作延迟 latency 拍生效（模拟实时控制的相位延迟，sim2real）
      let effDir = dir;
      if (CFG.latency > 0) {
        delayQ.push(dir);
        effDir = delayQ.length > CFG.latency ? delayQ.shift() : 0;
      }
      const res = ZT.step(effDir);
      steps++;
      // 存活奖励：prog=true 时随进度递增（越接近终点每帧越值钱，引导它走完而不是苟在前段）
      rew += 0.002 * (CFG.prog ? 1 + 2 * res.tick / 3600 : 1);
      for (const e of res.events) {
        if (e.type === 'land') {
          if (e.lost > 0) {
            const f0 = leftNow;
            leftNow = Math.max(0, leftNow - e.lost / 10000);
            rew -= (util(f0) - util(leftNow)) * 100;   // 被砍：效用差分（指数效用下高完整度时挨刀更疼）
            dmgStep = 1;                           // aux 监督：本决策步发生了伤害
          }
          else rew += CFG.dodge;                   // 干净躲闪正奖励
        }
      }
      if (res.done) {
        rew += res.win ? util(res.left / 10000) : -CFG.death;  // 胜利按效用给分 / 死亡惩罚
        fin = true; win = res.win;
        break;
      }
    }
    states.push(feat); actions.push(act); rewards.push(rew); dmgs.push(dmgStep);
    if (fin) { done = true; break; }
  }
  // ---- 压缩打包：Float32 base64 ----
  const T = states.length, D = ZTF.DIM;
  // float16 打包：传输字节数减半（特征值都在小范围，精度损失可忽略）
  const has16 = typeof Float16Array !== 'undefined';
  const buf = has16 ? new Float16Array(T * D) : new Float32Array(T * D);
  for (let i = 0; i < T; i++) for (let j = 0; j < D; j++) buf[i * D + j] = states[i][j];
  const rb = new Float32Array(rewards.concat(dmgs.map(Number)));  // 前 T 个 reward，后 T 个伤害标记
  const bytes = new Uint8Array(buf.buffer), rbytes = new Uint8Array(rb.buffer);
  let s1 = '', s2 = '';
  for (let i = 0; i < bytes.length; i += 32768) s1 += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
  for (let i = 0; i < rbytes.length; i += 32768) s2 += String.fromCharCode.apply(null, rbytes.subarray(i, i + 32768));
  out.push({ sb: btoa(s1), rb: btoa(s2), acts: actions, T,
             meta: { win, left: ZT.raw().left, cm: ZT.raw().tick / 60 * 5, ticks: ZT.raw().tick } });
}
return JSON.stringify(out);
})()''' % json.dumps({
            'weights': weights_flat, 'n': n_episodes, 'seed': seed if seed else None,
            'temp': temp, 'death': death, 'dodge': dodge, 'utilk': utilk,
            'curr': curr, 'prog': prog, 'K': kskip, 'latency': latency,
        })
        raw = self.ev(expr)
        eps = []
        for e in json.loads(raw):
            T = e['T']
            sb = base64.b64decode(e['sb'])
            row_bytes = len(sb) // T
            if row_bytes % 2 == 0 and (row_bytes // 2) in (49, 61, 69) and (row_bytes // 4) not in (49, 61, 69):
                states = np.frombuffer(sb, dtype=np.float16).astype(np.float32).reshape(T, -1).copy()
            elif row_bytes % 4 == 0:
                states = np.frombuffer(sb, dtype=np.float32).reshape(T, -1).copy()
            else:
                states = np.frombuffer(sb, dtype=np.float16).astype(np.float32).reshape(T, -1).copy()
            rb = base64.b64decode(e['rb'])
            rr = np.frombuffer(rb, dtype=np.float32)
            if len(rr) == 2 * T:   # 新格式：后半是伤害标记
                rewards = rr[:T].copy(); dmg = rr[T:].copy()
            else:
                rewards = rr.copy(); dmg = np.zeros(T, dtype=np.float32)
            eps.append({'states': states, 'actions': np.array(e['acts'], dtype=np.int64),
                        'rewards': rewards, 'dmg': dmg, 'meta': e['meta']})
        return eps
