import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from PPO.PPO import PPO
from Others import *

EP_MAX = 2000
EP_LEN = 100
GAMMA = 0.9
BATCH = 16

low_limit = -4
high_limit = 4
max_reward = float('inf')
max_reward_state = None

test_path = r'../csv/test1.csv'
train_path = r'../csv/train1.csv'
try:
    train_data = pd.read_csv(train_path, encoding="gbk")
except UnicodeDecodeError:
    train_data = pd.read_csv(train_path, encoding="utf-8")
test_data = get_test(test_path)
x = train_data['大钩负荷(KN)'].tolist()
y = train_data['大钩位置(m)'].tolist()

ppo = PPO()
all_ep_r = []

for ep in range(EP_MAX):
    # 在 [-5, 5] 范围内生成状态
    s = [2., -1., 2., -0., -1., -2., 0., -0., 1., 0., -2., -2., 3., 0., 2., 0., -0., 1., -1., -0.]

    buffer_s, buffer_a, buffer_r = [], [], []
    ep_r = 0
    for t in range(EP_LEN):  # in one episode
        # 选择动作，在此问题中action即为对x，y的改变，也即Δx和Δy
        a = ppo.choose_action(np.array(s))

        # 评估目标函数
        r = demo_func(x, y, test_data, s)
        temp_r = r
        temp_s = s
        buffer_s.append(np.array(s))
        buffer_a.append(a)
        buffer_r.append((r + 8) / 8)  # normalize reward, find to be useful
        s_ = s + a
        s_ = np.clip(s_, low_limit, high_limit)
        s = s_
        ep_r += r

        # update ppo
        if (t + 1) % BATCH == 0 or t == EP_LEN - 1:
            v_s_ = ppo.get_v(np.array(s))
            discounted_r = []
            for r in buffer_r[::-1]:
                v_s_ = r + GAMMA * v_s_
                discounted_r.append(v_s_)
            discounted_r.reverse()

            bs, ba, br = np.vstack(buffer_s), np.vstack(buffer_a), np.array(discounted_r)[:, np.newaxis]
            buffer_s, buffer_a, buffer_r = [], [], []
            ppo.update(bs, ba, br)

            # 记录最小奖励值及其对应状态
            if temp_r > max_reward:
                max_reward = temp_r
                max_reward_state = np.array(temp_s)

        # 在这里加入打印目标函数的值以及对应的 x，y 值
        print(f"Ep: {ep} | Step: {t} | Value: {temp_r} | state: {temp_s}")


    # 在这里加入打印整个回合的奖励值
    print(f"Ep: {ep} | Total Episode Reward: {ep_r}")

    if ep == 0:
        all_ep_r.append(ep_r)
    else:
        all_ep_r.append(all_ep_r[-1] * 0.9 + ep_r * 0.1)
    if np.isnan(ep_r):
        print("Warning: Episode reward is NaN.")
    else:
        print(
            'Ep: %i' % ep,
            "|Ep_r: %i" % ep_r,
        )

plt.plot(np.arange(len(all_ep_r)), all_ep_r)
plt.xlabel('Episode')
plt.ylabel('Moving averaged episode reward')
plt.show()

max_objective_value = demo_func(train_data, test_data, max_reward_state)
print(f"准确率最高的参数: ({max_reward_state})")
print(f"对应的最小值: {max_objective_value}")
