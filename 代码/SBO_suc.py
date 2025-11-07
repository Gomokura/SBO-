# -*- coding: UTF-8 -*-
# @Time : 2022/12/15 0:51
# @Author : Yao
# @File : SBO_suc.py
# @Software : PyCharm
import random  # random Function
import numpy as np  # numpy operations
import pandas as pd
import matplotlib.pyplot as plt
import math
from sklearn import linear_model
import sklearn.metrics
from scipy import stats
import csv
from scipy.stats import norm


class SBO():
    def __init__(self, pop_size=50, n_dim=2, alpha=0.94, lb=-1e5, ub=1e5, max_iter=1000, func=None):
        self.pop = pop_size  # population size
        self.n_dim = n_dim
        self.alpha = alpha  # 步长的最大阈值
        self.func = func
        self.max_iter = max_iter  # max iter
        self.z = 0.02  # z是缩放比例因子
        self.r_mutate = 0.05  # 变异概率

        self.lb, self.ub = np.array(lb) * np.ones(self.n_dim), np.array(ub) * np.ones(self.n_dim)
        assert self.n_dim == len(self.lb) == len(self.ub), 'dim == len(lb) == len(ub) is not True'
        assert np.all(self.ub > self.lb), 'upper-bound must be greater than lower-bound'

        self.X = np.random.uniform(low=self.lb, high=self.ub, size=(self.pop, self.n_dim))
        self.Y = [self.func(self.X[i]) for i in range(len(self.X))]  # y = f(x) for all particles

        self.pbest_x = self.X.copy()  # personal best location of every particle in history
        self.pbest_y = [np.inf for i in range(self.pop)]  # best image of every particle in history
        self.fit = [1 / (1 + self.Y[i]) if self.Y[i] > 0 else 1 - self.Y[i] for i in range(self.pop)]
        self.prob = [self.fit[i] / sum(self.fit) for i in range(self.pop)]
        self.gbest_x = self.pbest_x.mean(axis=0).reshape(1, -1)  # global best location for all particles
        self.gbest_y = np.inf  # global best y for all particles
        self.gbest_y_hist = []  # gbest_y of every iteration
        self.update_gbest()

    def update_pbest(self):
        '''
        personal best
        :return:
        '''
        for i in range(len(self.Y)):
            if self.pbest_y[i] > self.Y[i]:
                self.pbest_x[i] = self.X[i]
                self.pbest_y[i] = self.Y[i]

    def update_gbest(self):
        '''
        global best
        :return:
        '''
        idx_min = self.pbest_y.index(min(self.pbest_y))
        if self.gbest_y > self.pbest_y[idx_min]:
            self.gbest_x = self.X[idx_min, :].copy()
            self.gbest_y = self.pbest_y[idx_min]

    def cal_prob(self):
        self.fit = [1 / (1 + self.Y[i]) if self.Y[i] > 0 else 1 - self.Y[i] for i in range(self.pop)]
        self.prob = [self.fit[i] / sum(self.fit) for i in range(self.pop)]

    def update(self, iter_num):
        idx_min = self.Y.index(min(self.Y))
        for i in range(self.pop):
            # roulette wheel
            for k in range(self.n_dim):
                select_list = []
                while len(select_list) < 1:
                    select_list = []
                    r = np.random.rand(1)
                    for kk in range(len(self.prob)):
                        if self.prob[kk] > (r[0]):
                            select_list.append(kk)
                j = random.choice(select_list)
                lemta = self.alpha / (1 + self.prob[j])
                try:
                    self.X[i, k] += lemta * 0.5 * (self.X[j, k] + self.gbest_x[0][k] - 2 * self.X[i, k])
                except:
                    self.X[i, k] += lemta * 0.5 * (self.X[j, k] + self.gbest_x[k] - 2 * self.X[i, k])

            # 变异
            if np.random.rand(1) < self.r_mutate and i != idx_min:
                for j in range(self.n_dim):
                    # 正态分布 Satin bowerbird optimizer: A new optimization algorithm to optimize
                    # ANFIS for software development effort estimation.pdf
                    self.X[i][j] += self.z * np.random.normal() * (self.ub[j] - self.lb[j])
        self.X = np.clip(self.X, self.lb, self.ub)
        self.Y = [self.func(self.X[i]) for i in range(len(self.X))]

    def mutate(self):
        # 没有用上这个函数
        idx_min = self.Y.index(min(self.Y))
        for i in range(self.pop):
            if np.random.rand(1)[0] < self.r_mutate and i != idx_min:
                for j in range(self.n_dim):
                    self.X[i][j] += self.z * np.random.normal() * (self.ub[j] - self.lb[j])
        self.X = np.clip(self.X, self.lb, self.ub)
        self.Y = [self.func(self.X[i]) for i in range(len(self.X))]

    def run(self):
        for i in range(self.max_iter):
            print(f'{i}\t{self.gbest_y}\t{self.gbest_x}')
            self.update(i)
            self.cal_prob()
            self.update_pbest()
            self.update_gbest()
            self.gbest_y_hist.append(self.gbest_y)
        self.best_x, self.best_y = self.gbest_x, self.gbest_y
        return self.best_x, self.best_y


# 计算斜率
def calculate_slope(x, y):
    slope, intercept, r_value, p_value, slope_std_error = stats.linregress(x, y)
    return slope


# 读取test
def get_test(data_path):
    with open(data_path, 'r', encoding="gbk") as cvsfile:
        reader = csv.reader(cvsfile)
        column = [row[0] for row in reader]
        column = list(map(int, column))
        return column


# Mann-Kendall趋势检验
def mk(data, alpha=0.1):  # 0<alpha<0.5 1-alpha/2为置信度
    n = len(data)
    # 计算S的值
    s = 0
    for j in range(n - 1):
        for i in range(j + 1, n):
            s += np.sign(data[i] - data[j])
    # 判断x里面是否存在重复的数，输出唯一数队列unique_x,重复数数量队列tp
    unique_x, tp = np.unique(data, return_counts=True)
    g = len(unique_x)
    # 计算方差VAR(S)
    if n == g:  # 如果不存在重复点
        var_s = (n * (n - 1) * (2 * n + 5)) / 18
    else:
        var_s = (n * (n - 1) * (2 * n + 5) - np.sum(tp * (tp - 1) * (2 * tp + 5))) / 18
    # 计算z_value
    if n <= 10:  # n<=10属于特例
        z = s / (n * (n - 1) / 2)
    else:
        if s > 0:
            z = (s - 1) / np.sqrt(var_s)
        elif s < 0:
            z = (s + 1) / np.sqrt(var_s)
        else:
            z = 0
    # 计算p_value，可以选择性先对p_value进行验证
    p = 2 * (1 - norm.cdf(abs(z)))
    # 计算Z(1-alpha/2)
    h = abs(z) > norm.ppf(1 - alpha / 2)
    # 趋势判断，-1下降，1上升，0保持
    if (z < 0) and h:
        trend = -1
    elif (z > 0) and h:
        trend = 1
    else:
        trend = 0
    return trend


'''
# 判断是否符合形状，1符合，0不符合
def judge_slope(x, y, flag):
    # 下钻斜边
    if flag == 1:
        return mk(x) == -1 and mk(y) == -1
    # 下钻下横边
    elif flag == 2:
        return mk(x) == -1 and mk(y) == 0
    # 下钻竖边
    elif flag == 3:
        return mk(x) == 0 and mk(y) == 1
    # 下钻上横边
    elif flag == 4:
        return mk(x) == 1 and mk(y) == 0
    # 起钻斜边
    elif flag == -1:
        return mk(x) == 1 and mk(y) == 1
    # 起钻右竖边
    elif flag == -2:
        return mk(x) == 0 and mk(y) == 1
    # 起钻横边
    elif flag == -3:
        return mk(x) == -1 and mk(y) == 0
    # 起钻左竖边
    elif flag == -4:
        return mk(x) == 0 and mk(y) == -1
'''


# 判断是否符合形状，1符合，0不符合
def judge_slope(x, y, flag):
    # 下钻斜边
    if flag == 1:
        return mk(y) == -1
    # 下钻下横边
    elif flag == 2:
        return mk(x) == -1
    # 下钻竖边
    elif flag == 3:
        return mk(y) == 1
    # 下钻上横边
    elif flag == 4:
        return mk(x) == 1

    # 起钻斜边
    elif flag == -1:
        return mk(x) == 1
    # 起钻右竖边
    elif flag == -2:
        return mk(y) == 1
    # 起钻横边
    elif flag == -3:
        return mk(x) == -1
    # 起钻左竖边
    elif flag == -4:
        return mk(y) == -1

    # 接单根下横边
    elif flag == 10:
        return mk(x) == -1
    # 接单根左竖边
    elif flag == 20:
        return mk(y) == 1
    # 接单根上横边
    elif flag == 30:
        return mk(x) == 1
    # 接单根右竖边
    elif flag == 40:
        return mk(y) == -1


def recognize(length, step, datapath, x):
    down_slope_zuo = x[0]
    down_slope_you = x[1]
    down_horizontal_down_zuo = x[2]
    down_horizontal_down_you = x[3]
    down_vertical_zuo = x[4]
    down_vertical_you = x[5]
    down_horizontal_up_zuo = x[6]
    down_horizontal_up_you = x[7]
    up_slope_zuo = x[8]
    up_slope_you = x[9]
    up_vertical_right_zuo = x[10]
    up_vertical_right_you = x[11]
    up_horizontal_zuo = x[12]
    up_horizontal_you = x[13]
    up_vertical_left_zuo = x[14]
    up_vertical_left_you = x[15]
    jie_vertical_zuo = x[16]
    jie_vertical_you = x[17]
    jie_horizontal_zuo = x[18]
    jie_horizontal_you = x[19]
    recognition = []
    try:
        data = pd.read_csv(datapath, encoding="gbk")
    except UnicodeDecodeError:
        data = pd.read_csv(datapath, encoding="utf-8")
    for i in range(0, length):
        recognition.append(0)
    data['大钩负荷(KN)'] = pd.to_numeric(data['大钩负荷(KN)'], errors='coerce')
    data['大钩位置(m)'] = pd.to_numeric(data['大钩位置(m)'], errors='coerce')
    x = data['大钩负荷(KN)'].tolist()
    y = data['大钩位置(m)'].tolist()
    state = 0
    start = 0
    flag = 0
    for i in range(length, len(data), step):
        sx = x[i - length: i]
        sy = y[i - length: i]
        recognition.append(0)
        try:
            slope = calculate_slope(sx, sy)
        except ValueError:
            continue
        # 状态0
        if state == 0:
            # 出现接单根横边
            if jie_horizontal_zuo >= slope >= jie_horizontal_you and judge_slope(sx, sy, 10):
                # 进入状态10
                state = 10
                # 记录可能开始接单根的时间点
                start = i
                continue
            # 出现起钻斜边，表示此时可能可似起钻
            if up_slope_zuo >= slope >= up_slope_you and judge_slope(sx, sy, -1):
                # 进入状态-1
                state = -1
                # 记录可能开始起钻的时间点
                start = i
                continue
            # 其出现下钻斜边，此时表示可能开始下钻
            elif down_slope_zuo >= slope >= down_slope_you and judge_slope(sx, sy, 1):
                # 进入状态1
                state = 1
                # 记录可能开始下钻的时间点
                start = i
                continue
            else:
                continue

        # 状态1下钻
        if state == 1:
            # 状态1且出现横边
            if down_horizontal_down_zuo >= slope >= down_horizontal_down_you and judge_slope(sx, sy, 2):
                # 进入状态2
                state = 2
                continue
            # 还在斜边状态
            elif down_slope_zuo >= slope >= down_slope_you and judge_slope(sx, sy, 1):
                continue
            # 状态1且在改变过程中
            elif down_slope_you > slope > down_horizontal_down_zuo:
                continue
            # 状态1出现错误
            else:
                if flag == 1:
                    for j in range(start, i):
                        recognition[j] = 5
                    flag = 0
                # 清空当前状态
                state = 0
                continue

        # 状态2
        if state == 2:
            # 状态2且出现竖边
            if slope <= down_vertical_zuo or slope >= down_vertical_you and judge_slope(sx, sy, 3):
                # 进入状态3
                state = 3
                continue
            # 还在横边状态
            elif down_horizontal_down_zuo >= slope >= down_horizontal_down_you and judge_slope(sx, sy, 2):
                continue
            # 状态2且在改变过程中
            elif down_horizontal_down_you > slope > down_vertical_zuo:
                continue
            # 状态2且出现错误
            else:
                if flag == 1:
                    for j in range(start, i):
                        recognition[j] = 5
                    flag = 0
                # 清空当前状态
                state = 0
                continue

        # 状态3
        if state == 3:
            # 状态3且出现横边
            if down_horizontal_up_zuo >= slope >= down_horizontal_up_you and judge_slope(sx, sy, 4):
                # 进入状态4
                state = 4
                continue
            # 还在竖边状态
            elif (slope <= down_vertical_zuo or slope >= down_vertical_you) and judge_slope(sx, sy, 3):
                continue
            # 状态3且在改变过程中
            elif down_vertical_you > slope > down_horizontal_up_zuo:
                continue
            # 状态3且出现错误
            else:
                if flag == 1:
                    for j in range(start, i):
                        recognition[j] = 5
                    flag = 0
                # 清空当前状态
                state = 0
                continue

        # 状态4
        if state == 4:
            # 状态4且出现斜边
            if down_slope_zuo >= slope >= down_slope_you and judge_slope(sx, sy, 1):
                # 进入状态1
                state = 1
                flag = 1
                # 完成转一个梯形
                for j in range(start, i):
                    recognition[j] = 5
                start = i
                continue
            # 且还在横边
            elif down_horizontal_up_zuo >= slope >= down_horizontal_up_you and judge_slope(sx, sy, 4):
                continue
            # 状态4在改变过程中
            elif not (down_slope_you >= slope >= down_horizontal_up_zuo):
                continue
            # 状态4且出现错误
            else:
                if flag == 1:
                    for j in range(start, i):
                        recognition[j] = 5
                    flag = 0
                # 清空当前状态
                state = 0
                continue

        # 起钻
        # 状态-1
        if state == -1:
            # 状态-1且出现竖边
            if slope <= up_vertical_right_zuo or slope >= up_vertical_right_you and judge_slope(sx, sy, -2):
                # 进入状态2
                state = -2
                continue
            # 还在斜边状态
            elif up_slope_zuo >= slope >= up_slope_you and judge_slope(sx, sy, -1):
                continue
            # 状态1且在改变过程中
            elif up_vertical_right_you > slope > up_slope_zuo:
                continue
            else:
                if flag == 1:
                    for j in range(start, i):
                        recognition[j] = 4
                    flag = 0
                # 清空当前状态
                state = 0
                continue

        # 状态-2
        if state == -2:
            # 状态-2且出现横边
            if up_horizontal_zuo >= slope >= up_horizontal_you and judge_slope(sx, sy, -3):
                # 进入状态3
                state = -3
                continue
            # 还在竖边状态
            elif (slope <= up_vertical_right_zuo or slope >= up_vertical_right_you) and judge_slope(sx, sy, -2):
                continue
            # 状态2且在改变过程中
            elif up_horizontal_you > slope > up_vertical_right_zuo:
                continue
            # 状态2且出现错误
            else:
                if flag == 1:
                    for j in range(start, i):
                        recognition[j] = 4
                    flag = 0
                # 清空当前状态
                state = 0
                continue

        # 状态-3
        if state == -3:
            # 状态-3且出现竖边
            if (slope <= up_vertical_left_zuo or slope >= up_vertical_left_you) and judge_slope(sx, sy, -4):
                # 进入状态4
                state = -4
                continue
            # 还在横边状态
            elif up_horizontal_zuo >= slope >= up_horizontal_you and judge_slope(sx, sy, -3):
                continue
            # 状态3且在改变过程中
            elif up_vertical_left_you > slope > up_horizontal_zuo:
                continue
            # 状态3且出现错误
            else:
                if flag == 1:
                    for j in range(start, i):
                        recognition[j] = 4
                    flag = 0
                # 清空当前状态
                state = 0
                continue

        # 状态4
        if state == -4:
            # 状态4且出现斜边
            if down_slope_zuo >= slope >= down_slope_you and judge_slope(sx, sy, -1):
                # 进入状态-1
                state = -1
                flag = 1
                # 完成转一个梯形
                for j in range(start, i):
                    recognition[j] = 4
                start = i
                continue
            # 且还在竖边
            elif (slope <= up_vertical_left_zuo or slope >= up_vertical_left_you) and judge_slope(sx, sy, -4):
                continue
            # 在转化过程中
            elif not (up_vertical_left_you > slope > up_slope_zuo):
                continue
            # 状态-4且出现错误
            else:
                if flag == 1:
                    for j in range(start, i):
                        recognition[j] = 4
                    flag = 0
                # 清空当前状态
                state = 0
                continue

        # 状态10 接单根横边
        if state == 10:
            # 出现竖边
            if jie_vertical_zuo >= slope or slope >= jie_vertical_you:
                # 进入状态20
                state = 20
                continue
            # 还在横边
            elif jie_horizontal_zuo >= slope >= jie_horizontal_you:
                continue
            # 转化过程中
            elif not (jie_vertical_you > slope > jie_horizontal_zuo):
                continue
            else:
                state = 0
                continue

        # 状态20 接单根竖边
        if state == 20:
            # 出现横边
            if jie_horizontal_zuo >= slope >= jie_horizontal_you:
                # 进入状态30
                state = 30
                continue
            # 还在竖边
            elif jie_vertical_zuo >= slope or slope >= jie_vertical_you:
                continue
            # 转化过程中
            elif not (jie_horizontal_you > slope > jie_vertical_zuo):
                continue
            else:
                state = 0
                continue

        # 状态30 接单根横边
        if state == 30:
            # 出现竖边
            if jie_vertical_zuo >= slope or slope >= jie_vertical_you:
                state = 40
                continue
            # 还在横边
            elif jie_horizontal_zuo >= slope >= jie_horizontal_you:
                continue
            # 转化过程中
            elif not (jie_vertical_you > slope > jie_horizontal_zuo):
                continue
            else:
                state = 0
                continue

        # 状态40 接单根竖边
        if state == 40:
            # 出现横边，完成一个接单根工况
            if jie_horizontal_zuo >= slope >= jie_horizontal_you:
                state = 0
                for j in range(start, i):
                    recognition[j] = 3
                continue
            # 还在竖边
            elif jie_vertical_zuo >= slope or slope >= jie_vertical_you:
                continue
            # 转化过程中
            elif not (jie_horizontal_you > slope > jie_horizontal_zuo):
                continue
            else:
                state = 0
                continue

    if flag == 1 and state != 0:
        for i in range(start, len(data)):
            recognition[i] = 5 if state in (1, 2, 3, 4) else 4
    return recognition


# 计算准确度
def accuracy(prediction, test):
    labels = [0, 1, 2, 3, 4, 5, 6]
    return sklearn.metrics.precision_score(test, prediction, labels=labels, average='micro')


# 矫正识别数组
def correct_results(results, length):
    for d in range(0, len(results)):
        if results[d] != 0:
            continue
        else:
            left = results[d - 1]
            flag = len(results)
            right = -1
            for i in range(d + 1, len(results)):
                if results[i] != 0:
                    right = results[i]
                    flag = i
                    break
            if flag != len(results):
                if left == right:
                    for i in range(d, flag):
                        results[i] = left
                else:
                    for i in range(d, flag):
                        results[i] = right
            else:
                for i in range(d, flag):
                    results[i] = left
    return results


def get_acc(test, train, x):
    recognition = recognize(35, 1, train, x)
    test = get_test(test)
    recognition = correct_results(recognition, 35)
    acc = accuracy(recognition, test)
    return acc


def demo_func(x):
    test_path = r'./csv/test2.csv'
    train_path = r'./csv/train2.csv'
    f = get_acc(test_path, train_path, x)
    d = 1 - f
    return d


if __name__ == '__main__':
    # 寻优效果不错，但是计算时间较长，有一部分原因是我频繁整体计算适应度值
    n_dim = 20
    lb = [-10 for i in range(n_dim)]
    ub = [10 for i in range(n_dim)]
    pop_size = 100
    max_iter = 100
    sbo = SBO(n_dim=n_dim, pop_size=pop_size, max_iter=max_iter, lb=lb, ub=ub, func=demo_func)
    best_x, bext_y = sbo.run()
    plt.plot(sbo.gbest_y_hist)
    plt.show()
