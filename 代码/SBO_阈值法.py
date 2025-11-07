# -*- coding: UTF-8 -*-
# @Time : 2022/12/27 17:25
# @Author : Yao
# @File : SBO_阈值法.py
# @Software : PyCharm
import random
import csv
import matplotlib.pyplot as plt
import sklearn.metrics
import os
import numpy as np
import pandas as pd
from sklearn import linear_model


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
def calculate_slope(data):
    reg = linear_model.LinearRegression()
    reg.fit(np.array(range(len(data))).reshape(-1, 1), np.array(data).reshape(-1, 1))
    slope = reg.coef_  # 斜率
    intercept = reg.intercept_  # 截距
    slope = slope[0][0]
    intercept = intercept[0]
    return slope


# 阈值法
def condition(DataPath, x):
    MinDepthDifference = x[0]
    MinIngressFlow = x[1]
    MinIngressFlowRate = x[2]
    MinHookLoad = x[3]
    MinHookLoadRate = x[4]
    MinHookHeight = x[5]
    MaxHookHeight = x[6]
    MinHookHeightRate = x[7]
    MinDrillDepthDifference = x[8]
    ConditionResult = []  # 工况识别结果
    length = 20  # 计算斜率步长
    info = pd.read_csv(DataPath, encoding="gbk")
    info['Time'] = pd.to_numeric(info['Time'], errors='coerce')
    info['井深(m)'] = pd.to_numeric(info['井深(m)'], errors='coerce')
    info['钻头深度(m)'] = pd.to_numeric(info['钻头深度(m)'], errors='coerce')
    info['平均钻压(KN)'] = pd.to_numeric(info['平均钻压(KN)'], errors='coerce')
    info['大钩负荷(KN)'] = pd.to_numeric(info['大钩负荷(KN)'], errors='coerce')
    info['大钩位置(m)'] = pd.to_numeric(info['大钩位置(m)'], errors='coerce')
    info['立压log(MPa)'] = pd.to_numeric(info['立压log(MPa)'], errors='coerce')
    info['出口流量log(%)'] = pd.to_numeric(info['出口流量log(%)'], errors='coerce')
    info['转盘转速(rpm)'] = pd.to_numeric(info['转盘转速(rpm)'], errors='coerce')
    info['入口流量log(L/s)'] = pd.to_numeric(info['入口流量log(L/s)'], errors='coerce')
    for index, row in info.iterrows():
        stage = []
        ConditionResult.append(0)
        # 空井工况
        if row['钻头深度(m)'] == 0 and row['立压log(MPa)'] == 0 and row['出口流量log(%)'] == 0 and row[
            '转盘转速(rpm)'] == 0 and row['钻头深度(m)'] == 0:
            continue

        # 其他工况
        if row['立压log(MPa)'] == 0 and row['出口流量log(%)'] == 0 and row['转盘转速(rpm)'] == 0 and row[
            '钻头深度(m)'] != 0:
            ConditionResult[index] = 6
            continue

        # 钻头深度与井深差
        # 有立压有入口流量有钻压且钻深与井深差距小
        if abs(row['钻头深度(m)'] - row['井深(m)']) < MinDepthDifference and row['平均钻压(KN)'] > 0 and row[
            '立压log(MPa)'] > 0 and row['入口流量log(L/s)'] > 0:
            # 钻进工况
            ConditionResult[index] = 1
            continue

        # 抛弃前面时间窗口大小个数据不计算斜率
        if index < length:
            continue

        # 入口流量大于最小入口流量
        if row['入口流量log(L/s)'] > MinIngressFlow:
            # 入口流量变化率
            IngressFlowRate = calculate_slope(info.loc[index - length: index + 1, '入口流量log(L/s)'].tolist())
            # 入口流量变化率小于最小入口流量变化率
            if abs(IngressFlowRate) < MinIngressFlowRate and row['立压log(MPa)'] > 0:
                if row['平均钻压(KN)'] == 0:
                    # 循环工况
                    ConditionResult[index] = 2
                    continue
                # 循环工况
                ConditionResult[index] = 2
            elif IngressFlowRate > MinIngressFlow:
                # 开泵过程
                stage.append(1)
            else:
                # 停泵过程
                stage.append(2)
        # 入口流量大于等于最小入口流量
        else:
            # 停泵状态
            stage.append(3)

        # 如果大钩负荷小于最小大钩负荷
        if row['大钩负荷(KN)'] < MinHookLoad:
            # 大钩空载
            stage.append(4)
        # 大钩负荷大于等于最小大钩负荷
        # 表示大钩非空载，带钻柱
        else:
            # 大钩负荷变化率
            HookLoadRate = calculate_slope(info.loc[index - length: index + 1, '大钩负荷(KN)'].tolist())
            # 大钩负荷变化率小于最小大钩负荷变化率
            if abs(HookLoadRate) < MinHookLoadRate:
                # 大钩负荷稳定
                stage.append(5)
            # 大钩负荷变化剧烈
            else:
                if HookLoadRate > MinHookLoadRate:
                    # 大钩负荷升高
                    stage.append(6)
                else:
                    # 大钩负荷降低
                    stage.append(7)

        # 大钩高度位置小于最小大钩高度
        if row['大钩位置(m)'] < MinHookHeight:
            # 大钩高度为最低值
            stage.append(8)
        # 大钩高度位置大于等于最小大钩高度
        else:
            if row['大钩位置(m)'] > MaxHookHeight:
                # 大钩高度为最高值
                stage.append(9)
            else:
                # 大钩高度变化率
                HookHeightRate = calculate_slope(info.loc[index - length: index + 1, '大钩位置(m)'])
                if abs(HookHeightRate) > MinHookHeightRate:
                    # 大钩高度变化剧烈
                    if HookHeightRate > MinHookHeightRate:
                        # 大钩高度升高
                        stage.append(10)
                    else:
                        # 大钩高度降低
                        stage.append(11)
                else:
                    # 大钩高度基本不变
                    stage.append(12)

        # 钻头深度差
        DrillDepthDifference = row['钻头深度(m)'] - info.loc[index - 1, '钻头深度(m)']
        # 钻头深度差小于最小钻头深度差
        if abs(DrillDepthDifference) < MinDrillDepthDifference:
            # 钻头深度不变
            stage.append(13)
        else:
            if DrillDepthDifference > 0:
                # 钻头深度下降
                stage.append(14)
            elif DrillDepthDifference < 0:
                # 钻头深度上升
                stage.append(15)
        # 接单根工况
        if (2 in stage and 10 in stage and 7 in stage) or (3 in stage and 12 in stage and 4 in stage) or (
                3 in stage and 10 in stage and 4 in stage) or (1 in stage and 11 in stage and 6 in stage):
            ConditionResult[index] = 3
        # 起钻工况
        elif (3 in stage and 10 in stage and 14 in stage) or (3 in stage and 12 in stage and 13 in stage) or (
                3 in stage and 11 in stage and 13 in stage):
            ConditionResult[index] = 4
        # 下钻工况
        elif (3 in stage and 10 in stage and 13 in stage) or (3 in stage and 12 in stage and 13 in stage) or (
                3 in stage and 11 in stage and 15 in stage):
            ConditionResult[index] = 5
        else:
            ConditionResult[index] = ConditionResult[index - 1]
    return ConditionResult


# 获取测试集数据
def get_test(Path):
    with open(Path, 'r') as cvsfile:
        reader = csv.reader(cvsfile)
        column = [row[0] for row in reader]
        column = list(map(int, column))
        return column


# 计算准确度
def accuracy(prediction, test):
    labels = [0, 1, 2, 3, 4, 5, 6]
    return sklearn.metrics.precision_score(test, prediction, labels=labels, average='micro')


def demo_func(x):
    test_path = r'./csv/up/up_test1.csv'
    train_path = r'./csv/up/up1.csv'
    test = get_test(test_path)
    recognition = condition(train_path, x)
    f = accuracy(recognition, test)
    d = 1 - f
    return d


if __name__ == "__main__":
    n_dim = 9
    lb = [0, 0, 0, 200, 0, 0, 30, 0, 0]
    ub = [0.5, 0.2, 0.1, 400, 10, 5, 40, 10, 0.5]
    pop_size = 100
    max_iter = 100
    sbo = SBO(n_dim=n_dim, pop_size=pop_size, max_iter=max_iter, lb=lb, ub=ub, func=demo_func)
    best_x, bext_y = sbo.run()
    plt.plot(sbo.gbest_y_hist)
    plt.show()
