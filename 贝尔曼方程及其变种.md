# 贝尔曼方程及其变种

## 0. 前置约束

**① 收益（回报）**

$$
G_t
=R_t+\gamma R_{t+1}+\gamma^2 R_{t+2}+\cdots
=R_t+\gamma G_{t+1}
$$

（关注当下，递推）

**② 状态价值函数（收益的期望值）**

$$
V_\pi(s)
=\mathbb E_\pi\left[G_t\mid S_t=s\right]
=\mathbb E\left[G_t\mid S_t=s,\pi\right]
=\mathbb E_\pi\left[R_t\mid S_t=s\right]
+\gamma\mathbb E_\pi\left[G_{t+1}\mid S_t=s\right]
$$

（期望线性性）

**③ 策略函数**

$\pi(a\mid s)$：在状态 $s$ 下采取行动 $a$ 的概率。

**④ 奖励函数**

$r(s,a,s')$。

**⑤ 状态转移概率**

$p(s'\mid s,a)$：以给定的状态作为参数，开启动作 $a$。

**⑥ 动作价值函数（Q 函数）**

$$
q_\pi(s,a)
=\mathbb E_\pi\left[G_t\mid S_t=s,A_t=a\right]
$$

在 $t$ 时刻的状态 $s$ 下采取行动 $a$，并从时刻 $t+1$ 开始根据策略 $\pi$ 采取行动。

**⑦ 确定性策略函数**

$a=\mu(s)$。

## 1. 未使用 Q 函数的贝尔曼方程

$$
\begin{aligned}
V_\pi(s)
&=\mathbb E_\pi\left[R_t\mid S_t=s\right]
+\gamma\mathbb E_\pi\left[G_{t+1}\mid S_t=s\right] \\
&=\sum_a\sum_{s'}\pi(a\mid s)p(s'\mid s,a)r(s,a,s')
+\gamma\mathbb E_\pi\left[G_{t+1}\mid S_t=s\right] \\
&=\sum_a\sum_{s'}\pi(a\mid s)p(s'\mid s,a)r(s,a,s')
+\gamma\sum_a\sum_{s'}\pi(a\mid s)p(s'\mid s,a)V_\pi(s') \\
&=\sum_a\pi(a\mid s)\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma V_\pi(s')\right]
\end{aligned}
$$

已确定 $s$，已确定 $a,s'$，完全确定 $S$ 的下一个状态的收益；$s$ 的下一个状态有多个。建立了 $S$ 与下一状态 $S'$ 的关系。

**方程①的应用：**

每个状态建立一个方程（需讨论状态后延的情况），建立方程组，可解出每个状态的状态价值函数；将万千的后续情况归到一点，以简化问题。

## 2. 使用 Q 函数的贝尔曼方程

状态价值函数的改写：

$$
V_\pi(s)=\sum_a\pi(a\mid s)q_\pi(s,a)
$$

$a$ 确定；遍历由 $s$ 可能产生的所有 action。

手稿 Demo：$s$ 按 $\pi(a\mid s)$ 分叉到 $a$，再按 $p(s'\mid s,a)$ 到 $s'$；$q(s,a)$ 分叉到 $s'$，再按策略到 $a'$。

$$
\begin{aligned}
q_\pi(s,a)
&=\mathbb E_\pi\left[G_t\mid S_t=s,A_t=a\right] \\
&=\mathbb E_\pi\left[R_t+\gamma G_{t+1}\mid S_t=s,A_t=a\right] \\
&=\mathbb E_\pi\left[R_t\mid S_t=s,A_t=a\right]
+\gamma\mathbb E_\pi\left[G_{t+1}\mid S_t=s,A_t=a\right] \\
&=\sum_{s'}p(s'\mid s,a)r(s,a,s')
+\gamma\sum_{s'}p(s'\mid s,a)\mathbb E_\pi\left[G_{t+1}\mid S_{t+1}=s'\right] \\
&=\sum_{s'}p(s'\mid s,a)\left[r(s,a,s')+\gamma V_\pi(s')\right] \\
&=\sum_{s'}p(s'\mid s,a)\left[r(s,a,s')+\gamma\sum_{a'}\pi(a'\mid s')q_\pi(s',a')\right]
\end{aligned}
$$

建立了 $q(s,a)$ 与下一时刻可能的 $q(s',a')$ 的关系。

## 3. 未使用 Q 函数的贝尔曼最优方程

由式①展开：

$$
V_\pi(s)=\sum_a\pi(a\mid s)\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma V_\pi(s')\right]
$$

若最优策略为 $\pi_*(a\mid s)$，则改写为：

$$
V_*(s)=\sum_a\pi_*(a\mid s)\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma V_*(s')\right]
$$

最优策略即我们会选择数值最大的所有动作、每个动作概率、每个动作带来的奖励。

即可改写为：

$$
V_*(s)=\max_a\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma V_*(s')\right]
$$

建立了最优策略下两相连状态的价值函数关系。

## 4. 使用 Q 函数的贝尔曼最优方程

由式②：

$$
q_\pi(s,a)=\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma\sum_{a'}\pi(a'\mid s')q_\pi(s',a')\right]
$$

若最优策略为 $\pi_*(a\mid s)$，则改写为：

$$
\begin{aligned}
q_*(s,a)
&=\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma\sum_{a'}\pi_*(a'\mid s')q_*(s',a')\right] \\
&=\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma\max_{a'}q_*(s',a')\right]
\end{aligned}
$$

建立了最优策略下两相连状态的 Q 函数关系。

## 5. 最优策略

贪心算法：状态 $s$ 下的最优行动

$$
\mu_*(s)=\arg\max_a q_*(s,a)
$$

（手稿旁注：局部最优）

$$
q_*(s,a)=\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma V_*(s')\right]
$$

改写为：

$$
\mu_*(s)
=\arg\max_a\sum_{s'}p(s'\mid s,a)
\left[r(s,a,s')+\gamma V_*(s')\right]
$$

即我们可用最优状态价值函数得到最优策略 $\mu_*(s)$。
