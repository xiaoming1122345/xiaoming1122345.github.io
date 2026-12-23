# -*- coding: utf-8 -*-
"""
斩击豆腐 PPO 训练脚本（T4 GPU）
------------------------------
用法: python3 rl/train_ppo.py [--iters 500] [--eps-per-batch 32]

流程:
  1. CDP 连上本地镜像页面, 注入特征/前向代码
  2. 每批: 页面内跑 N 局 rollout (~10ms/局) -> 轨迹回传
  3. Python 端 GAE + PPO 更新 (PyTorch, CUDA)
  4. 新权重发回页面, 循环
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

DIM = int(os.environ.get('ZTOFU_DIM', '49'))   # 观测维度（js_features v2=49, v3=61）
H = 64        # 隐藏层
ACTS = 3      # 动作数：左/停/右


class Policy(nn.Module):
    """策略+价值双头小网络；注意与 JS 端前向布局保持一致（tanh）"""
    def __init__(self, aux=False):
        super().__init__()
        self.l1 = nn.Linear(DIM, H)
        self.l2 = nn.Linear(H, H)
        self.pi = nn.Linear(H, ACTS)
        self.v = nn.Linear(H, 1)
        self.aux = nn.Linear(H, 1) if aux else None   # 伤害预测头：未来 HOR 步内是否挨刀

    def h2(self, x):
        return torch.tanh(self.l2(torch.tanh(self.l1(x))))

    def forward(self, x):
        h = torch.tanh(self.l1(x))
        h = torch.tanh(self.l2(h))
        return self.pi(h), self.v(h).squeeze(-1)


def flat_weights(pi_net):
    """导出 JS 端所需的扁平权重（只含策略部分）"""
    return TofuEnv.pack_weights(
        pi_net.l1.weight, pi_net.l1.bias,
        pi_net.l2.weight, pi_net.l2.bias,
        pi_net.pi.weight, pi_net.pi.bias)


GAMMA = 0.998

def compute_gae(rewards, values, done, gamma=None, lam=0.95):
    if gamma is None: gamma = GAMMA
    """单局 GAE；values 长度 T+1（最后 bootstrap 0，因为局内 done 即终止）"""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nextv = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * nextv - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    ret = adv + values[:T]
    return adv, ret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=500)
    ap.add_argument('--eps-per-batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--save', default='rl/checkpoints')
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--resume', type=int, default=1)
    ap.add_argument('--death', type=float, default=1.0)   # 死亡惩罚
    ap.add_argument('--dodge', type=float, default=0.3)   # 躲闪奖励
    ap.add_argument('--ent', type=float, default=0.005)   # 熵系数
    ap.add_argument('--cdp', type=int, default=29229)     # CDP 端口（用于多实验隔离）
    ap.add_argument('--utilk', type=float, default=0.0)  # 效用指数：0=线性, 4=e^4x 强指数
    ap.add_argument('--curr', type=int, default=0)   # 课程学习：随机起始 zone
    ap.add_argument('--prog', type=int, default=0)   # 存活奖励随进度递增
    ap.add_argument('--kskip', type=int, default=5)   # frame-skip：K 帧一个动作
    ap.add_argument('--gamma', type=float, default=0.998)  # 折扣：0.999 拉长站位规划视野
    ap.add_argument('--lr-final', type=float, default=0.0)  # >0 时 lr 线性衰减到该值（防表征震荡）
    ap.add_argument('--auxw', type=float, default=0.0)  # >0 开启伤害预测辅助头（稠密监督塑形表征）
    ap.add_argument('--latency', type=int, default=0)  # 动作延迟 tick 数（sim2real 对齐训练）
    args = ap.parse_args()
    global GAMMA
    GAMMA = args.gamma

    os.makedirs(args.save, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev)

    # —— 多标签页并行采样：每个标签独立渲染进程，吃满 CPU ——
    set_cdp(args.cdp)
    envs = connect_all(max_n=args.workers)
    print(f'并行环境数: {len(envs)}')
    import time as _t
    for e in envs:
        # 等页面加载完毕（ZT 注入对象出现）
        for _ in range(30):
            try:
                if e.ev('typeof window.ZT') == 'object':
                    break
            except Exception:
                pass
            _t.sleep(1)
        e.enter_train_mode()
        e.inject_features('rl/js_features_v2.js' if DIM == 49 else 'rl/js_features_v3.js' if DIM == 61 else 'rl/js_features_v5.js' if DIM == 91 else 'rl/js_features.js')
    dim = envs[0].ev('window.ZTF.DIM')
    assert dim == DIM, f'特征维度不一致: js={dim} py={DIM}'
    pool = ThreadPoolExecutor(max_workers=len(envs))
    print('特征注入 OK, DIM =', dim)

    net = Policy(aux=args.auxw > 0).to(dev)
    # 断点续训
    latest = os.path.join(args.save, 'policy_latest.pt')
    if os.path.exists(latest) and args.resume:
        net.load_state_dict(torch.load(latest, map_location=dev), strict=False)
        print('续训: 加载 policy_latest.pt')
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    log = open(os.path.join(args.save, 'train_log.jsonl'), 'a')
    best_left = 0.0

    for it in range(1, args.iters + 1):
        if args.lr_final > 0:  # 线性衰减：前期大步快学，后期小步稳表征
            lr_now = args.lr + (args.lr_final - args.lr) * (it / args.iters)
            for g in opt.param_groups: g['lr'] = lr_now
        t0 = time.time()
        # ---- 采样：权重发下页面，多标签并行批量 rollout ----
        W = flat_weights(net)
        per = max(1, args.eps_per_batch // len(envs))
        futs = [pool.submit(e.rollout_batch, W, per, args.temp, None, args.death, args.dodge, args.utilk, bool(args.curr), bool(args.prog), args.kskip, args.latency) for e in envs]
        eps = []
        for f in futs:
            eps.extend(f.result())
        for ep in eps:
            ep['rewards'] = ep['rewards'] * 0.1   # 奖励缩放：保护 tanh critic
        t_roll = time.time() - t0

        # ---- 整理 batch ----
        all_s, all_a, all_adv, all_ret = [], [], [], []
        ep_stats = []
        for ep in eps:
            S = torch.tensor(ep['states'], device=dev)
            with torch.no_grad():
                logits, vals = net(S)
            vals = vals.cpu().numpy()
            # bootstrap: 终态价值 0（游戏结束）
            vals_ext = np.concatenate([vals, [0.0]]).astype(np.float32)
            adv, ret = compute_gae(ep['rewards'], vals_ext, True)
            all_s.append(ep['states'])
            all_a.append(ep['actions'])
            all_adv.append(adv)
            all_ret.append(ret.astype(np.float32))
            ep_stats.append(ep['meta'])
            if args.auxw > 0:
                # aux 标签：未来 HOR 决策步内是否挨刀（稠密监督，每步都有信号）
                HOR = 14
                d = ep.get('dmg', np.zeros(len(adv), dtype=np.float32))
                T = len(d)
                lab = np.zeros(T, dtype=np.float32)
                for t in range(T):
                    lab[t] = 1.0 if d[t + 1:min(T, t + 1 + HOR)].sum() > 0 else 0.0
                ep['auxlab'] = lab

        if args.auxw > 0:
            AUXL = torch.tensor(np.concatenate([ep['auxlab'] for ep in eps]), device=dev)
        S = torch.tensor(np.concatenate(all_s), device=dev)
        A = torch.tensor(np.concatenate(all_a), device=dev)
        ADV = torch.tensor(np.concatenate(all_adv), device=dev)
        RET = torch.tensor(np.concatenate(all_ret), device=dev)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)

        # 旧策略 logp（采样时权重 == 当前权重，直接用当前前向代替）
        with torch.no_grad():
            logits0, _ = net(S)
            logp0 = torch.log_softmax(logits0, -1).gather(-1, A.unsqueeze(-1)).squeeze(-1)

        # ---- PPO 更新 ----
        n = len(S)
        idx = torch.arange(n, device=dev)
        for ep_i in range(args.epochs):
            perm = idx[torch.randperm(n)]
            for mb in range(0, n, 8192):
                b = perm[mb:mb + 8192]
                logits, vals = net(S[b])
                logp = torch.log_softmax(logits, -1).gather(-1, A[b].unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp(logp - logp0[b])
                s1 = ratio * ADV[b]
                s2 = torch.clamp(ratio, 0.8, 1.2) * ADV[b]
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = ((vals - RET[b]) ** 2).mean()
                ent = -(torch.log_softmax(logits, -1) * torch.softmax(logits, -1)).sum(-1).mean()
                loss = pi_loss + 0.5 * v_loss - args.ent * ent
                if args.auxw > 0:
                    h = net.h2(S[b])
                    aux_logit = net.aux(h).squeeze(-1)
                    aux_loss = nn.functional.binary_cross_entropy_with_logits(aux_logit, AUXL[b])
                    loss = loss + args.auxw * aux_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        # ---- 统计 ----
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
        log.flush()
        if it % 5 == 0 or wins > 0:
            print(f"iter {it}: 胜{wins}/{len(eps)} cm均值{line['cm_mean']} cm最高{line['cm_max']} 剩余均值{line['left_mean']}% 采样{line['ms_rollout']}ms")

        if it % 50 == 0:
            torch.save(net.state_dict(), os.path.join(args.save, f'policy_{it}.pt'))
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
