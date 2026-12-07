# 强化学习 · Reinforcement Learning

从贝尔曼方程开始，记录强化学习的学习路线、手稿整理与后续代码实验。这个分支和仓库里的其他专题分支一样独立演进，后续的 DP、TD、Q-learning 与 DQN 都会放在这里。

## 当前内容

- [贝尔曼方程及其变种](./贝尔曼方程及其变种.md)：从回报、V/Q 价值函数出发，推导贝尔曼期望方程与最优方程，并连接到策略评估、策略迭代和价值迭代。
- [`assets/bellman-backup.svg`](./assets/bellman-backup.svg)：一次 Bellman 备份的状态-动作-下一状态示意图。
- [`code/README.md`](./code/README.md)：后续代码实验的目录约定。

## 学习路线

```
贝尔曼方程
  → 动态规划（策略评估 / 策略迭代 / 价值迭代）
    → 蒙特卡洛
      → 时序差分（TD）
        → SARSA / Q-learning
          → DQN
            → 策略梯度 / PPO
```

## 说明

- 本分支为孤儿分支，与 `main` 没有共同历史，方便独立推进。
- 参考教材：《ゼロから作る Deep Learning ❹ 強化学習編》（斋藤康毅）及其[公开配套代码](https://github.com/oreilly-japan/deep-learning-from-scratch-4)；本分支只记录笔记与后续自己的实验，不直接搬运教材代码。
- 在线版笔记：<https://lucky-money-account.github.io/blog/post.html?p=rl-bellman>
- 仓库主页面：<https://github.com/lucky-money-account/repository_for_machine_learning>
