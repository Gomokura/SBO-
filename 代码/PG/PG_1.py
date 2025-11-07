from PolicyGradient import PolicyGradient
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
from Others import *

EP_MAX = 3000
EP_LEN = 200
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

RL = PolicyGradient(
    n_actions=20,
    n_features=20,
    learning_rate=0.02,
    reward_decay=0.99,
    # output_graph=True,
)

for ep in range(EP_MAX):
    s = np.random.uniform(low=low_limit, high=high_limit, size=20)
    for t in range(EP_LEN):
        a = RL.choose_action(np.array(s))
        r = demo_func(x, y, test_data, s)
        temp_r = r
        temp_s = s
        s_ = np.clip(s + a, low_limit, high_limit)
        RL.store_transition(np.array(s), a, r)
        RL.learn()
        s = s_

        # 记录最小奖励值及其对应状态
        if temp_r > max_reward:
            max_reward = temp_r
            max_reward_state = np.array(temp_s)
        # 在这里加入打印目标函数的值以及对应的 x，y 值
        print(f"Ep: {ep} | Step: {t} | Value: {temp_r} | state: {temp_s}")

    print(f"Ep: {ep} | Step: {t} | Value: {max_reward} | state: {max_reward_state}")

max_objective_value = demo_func(x, y, test_data, max_reward_state)
print(f"准确率最高的参数: ({max_reward_state})")
print(f"对应的最小值: {max_objective_value}")