// ============================================================
// 特征提取 + JS 端策略网络前向（由 Python 通过 CDP 注入页面）
// 这样迭代观测设计不需要重新打镜像补丁
// ============================================================

// ---------- 特征提取 ----------
// 输入：ZT.raw() 的原始状态快照
// 输出：固定长度特征向量（Float32 数组，长度 = 28）
//
// 布局：
//  [0]    x         豆腐横向位置 / 2        （归一化到 ~[-1,1]）
//  [1]    goal      目标位置 / 2
//  [2]    x-goal    追踪误差 / 2
//  [3]    spd       近期速度 / 0.075        （归一化到 [-1,1]）
//  [4]    left      剩余比例 left/10000     （1 → 0.1）
//  [5]    zone      区段 / 5
//  [6]    prog      进度 tick/3600
//  [7]    lbound    左边界 / 2
//  [8]    rbound    右边界 / 2
//  [9+]   最近 4 个斩击 × 5 维（不足补零）：
//         dt       到达倒计时 (due-tick)/120，clip 到 [0,2]
//         sin      线角度 sin(deg)
//         cos      线角度 cos(deg)
//         dx       线与豆腐的横向距离（粗略：把线平移到 y=0 求 x 截距减豆腐 x）
//         flags    hidden? -1 : net? 0 : 1     （类型编码）
// 豆腐横截面形状光栅化：在 nb 个横向采样点上求竖线穿过多边形的材料总长度
// 这是"完整度"背后的真实结构信息——左缺和右缺躲法完全不同，标量血量看不见
function polyProfile(poly, nb) {
  const out = [];
  for (let s = 0; s < nb; s++) {
    const sx = -0.55 + 1.1 * s / (nb - 1);
    const ys = [];
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      if (a[0] !== b[0]) {
        const t = (sx - a[0]) / (b[0] - a[0]);
        if (t >= 0 && t < 1) ys.push(a[1] + t * (b[1] - a[1]));
      }
    }
    ys.sort((p, q) => p - q);
    let len = 0;
    for (let i = 0; i + 1 < ys.length; i += 2) len += ys[i + 1] - ys[i];
    out.push(Math.min(1.3, len) / 1.3);
  }
  return out;
}

window.ZTF = {
  // v2：每波 10 维 = dt + 类型标记 + 线1(sin,cos,dx) + 线2(sin,cos,dx) + 双手
  // 棋盘格双线/网格从此完整可见；hidden 波抹线位置但保留持刀手（人眼可见信息）
  // v3：+12 维豆腐形状横向 profile（哪边缺了肉直接影响下一刀怎么躲）
  // v4：+4 维本体 bbox（宽/高/左右檐口）+4 维各波 gap 逃生缺口相对位置（"中间能不能站"的直接答案）
  DIM: 9 + 4 * 10 + 12 + 4 + 4,
  feat(r) {
    const out = [
      r.x / 2, r.goal / 2, (r.x - r.goal) / 2,
      r.spd / 0.075, r.left / 10000, r.zone / 5,
      r.tick / 3600, r.lbound / 2, r.rbound / 2
    ];
    for (let i = 0; i < 4; i++) {
      const w = r.waves[i];
      if (!w) { out.push(0,0,0,0,0,0,0,0,0,0); continue; }
      const dt = Math.max(0, Math.min(2, (w.due - r.tick) / 120));
      const vis = 1;   // hidden 波也全额可见：主厨持刀手动作本就暴露落点（chef.chop），人眼公平
      const flag = w.hidden ? -1 : w.net ? 0 : 1;
      out.push(dt, flag);
      for (let li = 0; li < 2; li++) {
        const L = w.lines[li];
        if (!L) { out.push(0, 0, 0); continue; }
        const rad = (L.deg || 90) * Math.PI / 180;
        const xint = Math.abs(L.nx) > 1e-6 ? L.d / L.nx : 0;
        out.push(Math.sin(rad) * vis, Math.cos(rad) * vis, (xint - r.x) / 2 * vis);
      }
      // 持刀手：左=-1 右=+1，每线一个（人类看刀猜线的关键线索，hidden 也给）
      const h1 = w.lines[0] && w.lines[0].hand != null ? w.lines[0].hand * 2 - 1 : 0;
      const h2 = w.lines[1] && w.lines[1].hand != null ? w.lines[1].hand * 2 - 1 : 0;
      out.push(h1, h2);
    }
    // v3: 形状 profile（poly 缺失时补 1 = 完整豆腐）
    if (r.poly && r.poly.length >= 3) out.push.apply(out, polyProfile(r.poly, 12));
    else out.push(1,1,1,1,1,1,1,1,1,1,1,1);
    // v4: 本体 bbox——知道自己"有多宽、檐口在哪"才知道该躲多远
    if (r.poly && r.poly.length >= 3) {
      let xn = 1e9, xx = -1e9, yn = 1e9, yx = -1e9;
      for (const p of r.poly) {
        if (p[0] < xn) xn = p[0]; if (p[0] > xx) xx = p[0];
        if (p[1] < yn) yn = p[1]; if (p[1] > yx) yx = p[1];
      }
      out.push((xx - xn) / 1.0, (yx - yn) / 1.3, xn / 0.5, xx / 0.5);
    } else out.push(1, 1, -1, 1);
    // v4: 各波 gap 逃生缺口相对位置（游戏几何判定的活口，人眼可见）
    for (let i = 0; i < 4; i++) {
      const w = r.waves[i];
      out.push(w && w.gap != null ? (w.gap - r.x) / 2 : 0);
    }
    return out;
  }
};

// ---------- 策略网络前向（MLP，结构与 PyTorch 端一致）----------
// 权重格式：{w1,b1,w2,b2,w3,b3} 扁平数组，层结构 [DIM,H,H,3]
// 输出：argmax 动作 0/1/2（训练期由 Python 采样， rollout 内 eps 探索在 JS 做）
window.ZTP = {
  H: 64,
  make(W) {
    const D = window.ZTF.DIM, H = 64;
    // 解包扁平权重，转 Float32Array 连续内存（cache 友好，热循环零分配）
    let off = 0;
    const take = n => { const a = new Float32Array(W.slice(off, off + n)); off += n; return a; };
    const w1 = take(D * H), b1 = take(H), w2 = take(H * H), b2 = take(H), w3 = take(H * 3), b3 = take(3);
    // 第一层转置成 [H][D] 行主序：内层循环顺序访问，命中率拉满
    const w1t = new Float32Array(D * H);
    for (let i = 0; i < D; i++) for (let j = 0; j < H; j++) w1t[j * D + i] = w1[i * H + j];
    const w2t = new Float32Array(H * H);
    for (let i = 0; i < H; i++) for (let j = 0; j < H; j++) w2t[j * H + i] = w2[i * H + j];
    const h1 = new Float32Array(H), h2 = new Float32Array(H);   // 复用缓冲
    return { w1t, w2t, w3, b1, b2, b3, h1, h2, D, H };
  },
  logits(net, x) {
    const { w1t, w2t, w3, b1, b2, b3, h1, h2, D, H } = net;
    for (let j = 0; j < H; j++) {
      let s = b1[j];
      const off1 = j * D;
      for (let i = 0; i < D; i++) s += x[i] * w1t[off1 + i];
      h1[j] = Math.tanh(s);
    }
    for (let j = 0; j < H; j++) {
      let s = b2[j];
      const off2 = j * H;
      for (let i = 0; i < H; i++) s += h1[i] * w2t[off2 + i];
      h2[j] = Math.tanh(s);
    }
    const out = [];
    for (let j = 0; j < 3; j++) {
      let s = b3[j];
      for (let i = 0; i < H; i++) s += h2[i] * w3[i * 3 + j];   // [H,3] 行主序
      out.push(s);
    }
    return out;
  },
  // 采样动作：eps-greedy + softmax 采样（训练用）
  sample(net, x, temp) {
    const z = this.logits(net, x);
    const m = Math.max(...z);
    const e = z.map(v => Math.exp((v - m) / (temp || 1)));
    const sum = e.reduce((a, b) => a + b, 0);
    let r = Math.random() * sum;
    for (let i = 0; i < 3; i++) { r -= e[i]; if (r <= 0) return { act: i, logp: Math.log(e[i] / sum), logits: z }; }
    return { act: 2, logp: Math.log(e[2] / sum), logits: z };
  }
};
