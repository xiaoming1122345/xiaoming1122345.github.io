# -*- coding: utf-8 -*-
"""
================================================================
斩击豆腐 PPO 训练脚本 · 学习注释版
================================================================
整体架构一句话：
    浏览器里的游戏环境跑 rollout（采样） -> 轨迹回传 python
    -> torch 在 GPU 上做 PPO 更新 -> 新权重发回浏览器 -> 循环

为什么这样设计：游戏本体是 JS 的，没法搬到 python；
但 rollout 只需要前向（轻量），训练才需要反向（重量）。
所以"采样在 JS、学习在 torch"，各取所长。
================================================================
"""
import argparse
import time
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tofu_env import connect, connect_all, TofuEnv, set_cdp
from concurrent.futures import ThreadPoolExecutor

DIM = int(os.environ.get('ZTOFU_DIM', '49'))   # 观测维度：69（v4 特征：本体9 + 波4×10 + 形状12 + bbox4 + gap4）
H = 64        # 隐藏层宽度。整个网络只有 8835 个参数——这游戏不需要大模型
ACTS = 3      # 动作数：左移 / 不动 / 右移（离散动作空间）


# ================================================================
# 1. 网络结构：策略头 + 价值头 + 伤害辅助头，共享躯干
# ================================================================
class Policy(nn.Module):
    """一个躯干三头输出。torch 的 nn.Module 核心机制：
    - __init__ 里注册的子模块（nn.Linear 等）会被自动收进 parameters()
    - forward 定义前向计算图；backward 由 autograd 自动完成，不用手写
    """
    def __init__(self, aux=False):
        super().__init__()
        # nn.Linear(in, out)：y = xW^T + b，权重形状 [out, in]
        self.l1 = nn.Linear(DIM, H)      # 输入层 69 -> 64
        self.l2 = nn.Linear(H, H)        # 隐藏层 64 -> 64
        self.pi = nn.Linear(H, ACTS)     # 策略头：输出 3 个动作的 logits（未归一化分数）
        self.v = nn.Linear(H, 1)         # 价值头：输出标量 V(s)，critic
        self.aux = nn.Linear(H, 1) if aux else None
        # aux = 伤害预测头：预测"未来 HOR 步内会不会挨刀"（二分类）
        # 这是本项目效果最大的改动——给躯干一个稠密监督信号，
        # 逼它把表征学成"对刀的距离/时机敏感"，而不只靠稀疏的通关奖励

    def h2(self, x):
        """只取躯干特征（aux 头要用）"""
        return torch.tanh(self.l2(torch.tanh(self.l1(x))))

    def forward(self, x):
        # x: [batch, 69] 的一批观测
        h = torch.tanh(self.l1(x))
        h = torch.tanh(self.l2(h))
        # 返回动作 logits [batch,3] 和价值 [batch]
        # .squeeze(-1) 把 [batch,1] 压成 [batch]，不然后面广播容易出隐蔽 bug
        return self.pi(h), self.v(h).squeeze(-1)


def flat_weights(pi_net):
    """把 torch 权重展平成一维数组发给 JS 端。
    注意布局差异：torch Linear 权重是 [out, in]，JS 端按 [in, out] 行主序用，
    所以 pack_weights 里做了转置——跨语言传权重时布局不一致是最常见的坑。"""
    return TofuEnv.pack_weights(
        pi_net.l1.weight, pi_net.l1.bias,
        pi_net.l2.weight, pi_net.l2.bias,
        pi_net.pi.weight, pi_net.pi.bias)


GAMMA = 0.998   # 折扣因子。0.998 意味着 ~500 步后的奖励权重减半
                # ——这把"提前站位"的长期收益纳入考量，是打终盘的关键

# ================================================================
# 2. GAE（广义优势估计）：把"每一步的奖励"加工成"每一步有多好"
# ================================================================
def compute_gae(rewards, values, done, gamma=None, lam=0.95):
    if gamma is None: gamma = GAMMA
    """
    核心思想：直接拿总回报当监督信号噪声太大（一步好棋可能被后续运气掩盖）。
    GAE 用 TD 误差的指数加权平均来估计优势 A(s,a)：
        delta_t = r_t + gamma*V(s_{t+1}) - V(s_t)   # 这一步比预期好多少
        A_t = delta_t + gamma*lam*delta_{t+1} + (gamma*lam)^2*delta_{t+2} + ...
    lam=0.95 在"低偏差"（接近1，看得远）和"低方差"（接近0，只看眼前）之间折中。
    实现上从后往前递推，O(T) 一次算完。
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):   # 逆序递推是 GAE 的标准写法
        nextv = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * nextv - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    ret = adv + values[:T]   # 价值网络的目标值 = 优势 + 当前估计（恒等变形）
    return adv, ret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=500)        # 训练多少批
    ap.add_argument('--eps-per-batch', type=int, default=32) # 每批采样多少局
    ap.add_argument('--lr', type=float, default=3e-4)        # Adam 学习率
    ap.add_argument('--epochs', type=int, default=4)         # 每批数据复用几遍（PPO 的 off-policy 味来源）
    ap.add_argument('--save', default='rl/checkpoints')
    ap.add_argument('--temp', type=float, default=1.0)       # 采样温度：>1 更探索，<1 更保守
    ap.add_argument('--workers', type=int, default=8)        # 并行浏览器标签数
    ap.add_argument('--resume', type=int, default=1)         # 断点续训
    ap.add_argument('--death', type=float, default=1.0)      # 死亡惩罚权重
    ap.add_argument('--dodge', type=float, default=0.3)      # 躲闪奖励权重
    ap.add_argument('--ent', type=float, default=0.005)      # 熵系数：防策略过早坍缩成死板动作
    ap.add_argument('--cdp', type=int, default=29229)        # Chrome 调试端口（多实验隔离用）
    ap.add_argument('--utilk', type=float, default=0.0)      # 效用指数：剩余血量奖励的非线性程度
    ap.add_argument('--curr', type=int, default=0)           # 课程学习：随机从某个 zone 开局
    ap.add_argument('--prog', type=int, default=0)           # 存活奖励随进度递增
    ap.add_argument('--kskip', type=int, default=5)          # frame-skip：K 帧才做一个决策（降维度爆炸）
    ap.add_argument('--gamma', type=float, default=0.998)
    ap.add_argument('--lr-final', type=float, default=0.0)   # >0 时学习率线性衰减（防后期震荡）
    ap.add_argument('--auxw', type=float, default=0.0)       # >0 开启伤害预测辅助头（本项目胜负手）
    ap.add_argument('--latency', type=int, default=0)        # 模拟动作延迟 tick 数（sim2real 对齐）
    args = ap.parse_args()
    global GAMMA
    GAMMA = args.gamma

    os.makedirs(args.save, exist_ok=True)
    # torch 设备选择：有 GPU 用 cuda 否则 cpu。后面 .to(dev) 把张量/模型放上去
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev)

    # ============================================================
    # 3. 环境连接：多个 chrome 标签页并行采样
    # ============================================================
    set_cdp(args.cdp)
    envs = connect_all(max_n=args.workers)   # 每个标签页是独立渲染进程，真并行
    print(f'并行环境数: {len(envs)}')
    import time as _t
    for e in envs:
        for _ in range(30):
            try:
                if e.ev('typeof window.ZT') == 'object':   # ZT = 注入游戏的控制对象
                    break
            except Exception:
                pass
            _t.sleep(1)
        e.enter_train_mode()       # 加速模式：游戏逻辑以极速跑，不等渲染帧
        e.inject_features('rl/js_features_v2.js' if DIM == 49 else 'rl/js_features_v3.js' if DIM == 61 else 'rl/js_features_v5.js' if DIM == 91 else 'rl/js_features.js')
    dim = envs[0].ev('window.ZTF.DIM')
    assert dim == DIM, f'特征维度不一致: js={dim} py={DIM}'   # 防御性检查，维度错了全是垃圾数据
    pool = ThreadPoolExecutor(max_workers=len(envs))   # python 线程池并行等 CDP 回包（IO 密集，GIL 无碍）
    print('特征注入 OK, DIM =', dim)

    net = Policy(aux=args.auxw > 0).to(dev)   # 模型上 GPU
    latest = os.path.join(args.save, 'policy_latest.pt')
    if os.path.exists(latest) and args.resume:
        # strict=False 允许部分匹配（比如旧 checkpoint 没有 aux 头）
        net.load_state_dict(torch.load(latest, map_location=dev), strict=False)
        print('续训: 加载 policy_latest.pt')
    # Adam 优化器：对 PPO 这种目标一直变的非平稳问题，比 SGD 省心得多
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    log = open(os.path.join(args.save, 'train_log.jsonl'), 'a')
    best_left = 0.0

    # ================================================================
    # 4. 主训练循环：采样 -> 加工 -> 更新，重复 args.iters 次
    # ================================================================
    for it in range(1, args.iters + 1):
        if args.lr_final > 0:
            # 学习率线性衰减：前期大步快跑，后期小步精修（手动改 param_groups 是标准做法）
            lr_now = args.lr + (args.lr_final - args.lr) * (it / args.iters)
            for g in opt.param_groups: g['lr'] = lr_now
        t0 = time.time()

        # ---- 4a. 采样：当前权重发到各标签页，并行 rollout ----
        W = flat_weights(net)
        per = max(1, args.eps_per_batch // len(envs))
        # pool.submit 返回 future，f.result() 阻塞等结果——这是"批量异步任务"的标准模式
        futs = [pool.submit(e.rollout_batch, W, per, args.temp, None, args.death, args.dodge, args.utilk, bool(args.curr), bool(args.prog), args.kskip, args.latency) for e in envs]
        eps = []
        for f in futs:
            eps.extend(f.result())
        for ep in eps:
            ep['rewards'] = ep['rewards'] * 0.1   # 奖励缩放：数值太大 tanh 价值头容易饱和
        t_roll = time.time() - t0

        # ---- 4b. 加工：逐局算 GAE，拼成大 batch ----
        all_s, all_a, all_adv, all_ret = [], [], [], []
        ep_stats = []
        for ep in eps:
            S = torch.tensor(ep['states'], device=dev)   # numpy -> torch 张量，直接放上 GPU
            with torch.no_grad():
                # no_grad：这里只要前向结果，不建计算图——省显存省算力，推理/评估必备
                logits, vals = net(S)
            vals = vals.cpu().numpy()   # 回 cpu 转 numpy 做 GAE（标量循环在 numpy 里写更直观）
            vals_ext = np.concatenate([vals, [0.0]]).astype(np.float32)  # 终态价值补 0（游戏结束）
            adv, ret = compute_gae(ep['rewards'], vals_ext, True)
            all_s.append(ep['states'])
            all_a.append(ep['actions'])
            all_adv.append(adv)
            all_ret.append(ret.astype(np.float32))
            ep_stats.append(ep['meta'])
            if args.auxw > 0:
                # aux 标签构造：未来 HOR=14 个决策步内是否挨刀（1/0 二分类）
                # 挨刀事件在游戏里是稀疏的，但"未来会不会挨"每步都有定义——稠密！
                HOR = 14
                d = ep.get('dmg', np.zeros(len(adv), dtype=np.float32))
                T = len(d)
                lab = np.zeros(T, dtype=np.float32)
                for t in range(T):
                    lab[t] = 1.0 if d[t + 1:min(T, t + 1 + HOR)].sum() > 0 else 0.0
                ep['auxlab'] = lab

        if args.auxw > 0:
            AUXL = torch.tensor(np.concatenate([ep['auxlab'] for ep in eps]), device=dev)
        S = torch.tensor(np.concatenate(all_s), device=dev)      # [N, 69]
        A = torch.tensor(np.concatenate(all_a), device=dev)      # [N] 整数动作
        ADV = torch.tensor(np.concatenate(all_adv), device=dev)  # [N]
        RET = torch.tensor(np.concatenate(all_ret), device=dev)  # [N]
        # 优势标准化：均值0方差1——PPO 稳定性的重要保障，基本永远要做
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)

        # 记录"旧策略"的 log 概率。PPO 是 importance-sampling 家族的，
        # 需要 ratio = pi_new(a|s) / pi_old(a|s) 来衡量策略变了多少
        with torch.no_grad():
            logits0, _ = net(S)
            # log_softmax 后 gather 出实际采取动作的 logp——gather 是"按索引取值"的标准操作
            logp0 = torch.log_softmax(logits0, -1).gather(-1, A.unsqueeze(-1)).squeeze(-1)

        # ---- 4c. PPO 更新：同一批数据跑 epochs 遍 minibatch ----
        n = len(S)
        idx = torch.arange(n, device=dev)
        for ep_i in range(args.epochs):
            perm = idx[torch.randperm(n)]   # 随机打乱顺序（SGD 类方法的基本要求）
            for mb in range(0, n, 8192):    # minibatch 8192 一步吃满 T4
                b = perm[mb:mb + 8192]      # 索引切片取 batch
                logits, vals = net(S[b])
                logp = torch.log_softmax(logits, -1).gather(-1, A[b].unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp(logp - logp0[b])   # log 域相减再 exp = 除法
                # PPO 核心：裁剪的替代目标（clipped surrogate）
                # 直观理解：策略变化比例 ratio 被钳在 [0.8, 1.2]，
                # 防止一次更新把策略推得太远导致崩坏（这是 PPO 相对 TRPO 的简化版信任域）
                s1 = ratio * ADV[b]
                s2 = torch.clamp(ratio, 0.8, 1.2) * ADV[b]
                pi_loss = -torch.min(s1, s2).mean()   # min 取悲观者，前面负号因为要做梯度下降
                v_loss = ((vals - RET[b]) ** 2).mean()  # 价值头就是普通 MSE 回归
                # 熵奖励：动作分布越均匀熵越大——防止策略过早丧失探索能力
                ent = -(torch.log_softmax(logits, -1) * torch.softmax(logits, -1)).sum(-1).mean()
                loss = pi_loss + 0.5 * v_loss - args.ent * ent
                if args.auxw > 0:
                    # 辅助头用普通二分类交叉熵——它只为塑形表征服务，不直接影响动作
                    h = net.h2(S[b])
                    aux_logit = net.aux(h).squeeze(-1)
                    aux_loss = nn.functional.binary_cross_entropy_with_logits(aux_logit, AUXL[b])
                    loss = loss + args.auxw * aux_loss
                # torch 训练五部曲，顺序和细节都不能错：
                opt.zero_grad()      # 1. 清梯度（torch 默认累加，不清就越积越多）
                loss.backward()      # 2. autograd 反向传播，梯度写进各参数的 .grad
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # 3. 梯度裁剪防爆（RNN 时代传下来的保险）
                opt.step()           # 4. Adam 按 .grad 更新权重

        # ---- 4d. 统计与存档 ----
        wins = sum(1 for m in ep_stats if m['win'])
        cms = [m['cm'] for m in ep_stats]
        lefts = [m['left'] / 100 for m in ep_stats]
        line = {
            'iter': it,
            'win': wins, 'n': len(eps),
            'cm_mean': round(float(np.mean(cms)), 1),
            'cm_max': round(float(np.max(cms)), 1),
            'left_mean': round(float(np.mean(lefts)), 2),
            'ms_rollout': round(t_roll * 1000),
        }
        log.write(json_line := json_dumps(line) + '\n')
        log.flush()   # flush 保证崩溃也不丢日志——长训练必备
        if it % 5 == 0 or wins > 0:
            print(f"iter {it}: 胜{wins}/{len(eps)} cm均值{line['cm_mean']} cm最高{line['cm_max']} 剩余均值{line['left_mean']}% 采样{line['ms_rollout']}ms")

        if it % 50 == 0:
            torch.save(net.state_dict(), os.path.join(args.save, f'policy_{it}.pt'))
        # state_dict 是参数的字典，不含结构——加载时要先有同样的 nn.Module 骨架
        torch.save(net.state_dict(), os.path.join(args.save, 'policy_latest.pt'))

        cur = max(lefts)
        if cur > best_left:
            best_left = cur
            torch.save(net.state_dict(), os.path.join(args.save, 'policy_best.pt'))


def json_dumps(o):
    import json
    return json.dumps(o, ensure_ascii=False)


if __name__ == '__main__':
    main()

# ================================================================
# 附录：这套架构里真正值得注意的三件事
# ================================================================
# 1. 采样/训练分离：rollout 在浏览器 JS 里以 ~10ms/局 的极速跑
#    （游戏逻辑加速模式），python 只做批处理——GPU 几乎从不空转。
#
# 2. aux 伤害头是"表征工程"：它不直接教动作，而是强迫躯干把
#    输入特征加工成"对伤害敏感"的表示。稀疏奖励问题用稠密监督
#    绕开，这比调 reward shaping 优雅得多。
#
# 3. 网络小到 8835 参数不是妥协而是正确：观测特征已经是高度提炼
#    的结构化信息（刀线角度/缺口位置），不需要容量去"看懂画面"。
#    特征工程的深度决定了所需模型的浅度——这在 RL 里普遍成立。
