# -*- coding: UTF-8 -*-
# @Time : 2023/2/4 10:24
# @Author : Yao
# @File : SBO_demo1.py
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


# 计算f1分数时将识别数组不进行矫正，接单根采用的是判定坐标不动，识别错误后从start后一位开始识别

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


def recognize(length, step, datapath, x):
    MinDepthDifference = x[0]
    MinIngressFlow = x[1]
    MinIngressFlowRate = x[2]
    MinHookLoad = x[3]
    MinHookLoadRate = x[4]
    MinHookHeight = x[5]
    MaxHookHeight = x[6]
    MinHookHeightRate = x[7]
    recognition = []
    for i in range(0, length):
        recognition.append(0)
    try:
        data = pd.read_csv(datapath, encoding="gbk")
    except UnicodeDecodeError:
        data = pd.read_csv(datapath, encoding="utf-8")
    data['大钩负荷(KN)'] = pd.to_numeric(data['大钩负荷(KN)'], errors='coerce')
    data['大钩位置(m)'] = pd.to_numeric(data['大钩位置(m)'], errors='coerce')
    data['入口流量log(L/s)'] = pd.to_numeric(data['入口流量log(L/s)'], errors='coerce')
    HookLoad = data['大钩负荷(KN)'].tolist()
    HookHeight = data['大钩位置(m)'].tolist()
    IngressFlow = data['入口流量log(L/s)'].tolist()
    state = 0
    start = 0
    a = b = c = 0
    for i in range(length, len(data), step):
        recognition.append(0)
        # 还在阶段0，出现接单根阶段1
        if state == 0:
            sx = range(1, 1 + length, 1)
            sy = IngressFlow[i - length: i]
            try:
                IF = calculate_slope(sx, sy)
            except ValueError:
                IF = 0
            if IngressFlow[i] > MinIngressFlow and IF > MinIngressFlowRate:
                a = 1
            elif IngressFlow[i] > MinIngressFlow and abs(IF) > MinIngressFlowRate > IF:
                a = 2
            elif IngressFlow[i] < MinIngressFlow:
                a = 3

            sy = HookHeight[i - length: i]
            try:
                HH = calculate_slope(sx, sy)
            except ValueError:
                HH = 0
            if MaxHookHeight > HookHeight[i] > MinHookHeight and HH > MinHookHeightRate:
                b = 10
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and abs(HH) > MinHookHeightRate > HH:
                b = 11
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and HH < MinHookLoadRate:
                b = 12

            sy = HookLoad[i - length: i]
            try:
                HL = calculate_slope(sx, sy)
            except ValueError:
                HL = 0
            if HookLoad[i] < MinHookLoad:
                c = 4
            elif HookLoad[i] > MinHookLoad and HL > MinHookLoadRate:
                c = 6
            elif HookLoad[i] > MinHookLoad and abs(HL) > MinHookLoadRate > HL:
                c = 7

            if a == 2 and b == 10 and c == 7:
                state = 1
                start = i
                a = b = c = 0

        if state == 1:
            sx = range(1, 1 + length, 1)
            sy = IngressFlow[i - length: i]
            try:
                IF = calculate_slope(sx, sy)
            except ValueError:
                IF = 0
            if IngressFlow[i] > MinIngressFlow and IF > MinIngressFlowRate:
                a = 1
            elif IngressFlow[i] > MinIngressFlow and abs(IF) > MinIngressFlowRate > IF:
                a = 2
            elif IngressFlow[i] < MinIngressFlow:
                a = 3

            sy = HookHeight[i - length: i]
            try:
                HH = calculate_slope(sx, sy)
            except ValueError:
                HH = 0
            if MaxHookHeight > HookHeight[i] > MinHookHeight and HH > MinHookHeightRate:
                b = 10
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and abs(HH) > MinHookHeightRate > HH:
                b = 11
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and HH < MinHookLoadRate:
                b = 12

            sy = HookLoad[i - length: i]
            try:
                HL = calculate_slope(sx, sy)
            except ValueError:
                HL = 0
            if HookLoad[i] < MinHookLoad:
                c = 4
            elif HookLoad[i] > MinHookLoad and HL > MinHookLoadRate:
                c = 6
            elif HookLoad[i] > MinHookLoad and abs(HL) > MinHookLoadRate > HL:
                c = 7

            if a == 2 and b == 10 and c == 7:
                a = b = c = 0
            elif a == 3 and b == 12 and c == 4:
                state = 2
                a = b = c = 0
            else:
                state = 0
                a = b = c = 0

        if state == 2:
            sx = range(1, 1 + length, 1)
            sy = IngressFlow[i - length: i]
            try:
                IF = calculate_slope(sx, sy)
            except ValueError:
                IF = 0
            if IngressFlow[i] > MinIngressFlow and IF > MinIngressFlowRate:
                a = 1
            elif IngressFlow[i] > MinIngressFlow and abs(IF) > MinIngressFlowRate > IF:
                a = 2
            elif IngressFlow[i] < MinIngressFlow:
                a = 3

            sy = HookHeight[i - length: i]
            try:
                HH = calculate_slope(sx, sy)
            except ValueError:
                HH = 0
            if MaxHookHeight > HookHeight[i] > MinHookHeight and HH > MinHookHeightRate:
                b = 10
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and abs(HH) > MinHookHeightRate > HH:
                b = 11
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and HH < MinHookLoadRate:
                b = 12

            sy = HookLoad[i - length: i]
            try:
                HL = calculate_slope(sx, sy)
            except ValueError:
                HL = 0
            if HookLoad[i] < MinHookLoad:
                c = 4
            elif HookLoad[i] > MinHookLoad and HL > MinHookLoadRate:
                c = 6
            elif HookLoad[i] > MinHookLoad and abs(HL) > MinHookLoadRate > HL:
                c = 7

            if a == 3 and b == 12 and c == 4:
                a = b = c = 0
            elif a == 3 and b == 10 and c == 4:
                state = 3
                a = b = c = 0
            else:
                state = 0
                a = b = c = 0

        if state == 3:
            sx = range(1, 1 + length, 1)
            sy = IngressFlow[i - length: i]
            try:
                IF = calculate_slope(sx, sy)
            except ValueError:
                IF = 0
            if IngressFlow[i] > MinIngressFlow and IF > MinIngressFlowRate:
                a = 1
            elif IngressFlow[i] > MinIngressFlow and abs(IF) > MinIngressFlowRate > IF:
                a = 2
            elif IngressFlow[i] < MinIngressFlow:
                a = 3

            sy = HookHeight[i - length: i]
            try:
                HH = calculate_slope(sx, sy)
            except ValueError:
                HH = 0
            if MaxHookHeight > HookHeight[i] > MinHookHeight and HH > MinHookHeightRate:
                b = 10
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and abs(HH) > MinHookHeightRate > HH:
                b = 11
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and HH < MinHookLoadRate:
                b = 12

            sy = HookLoad[i - length: i]
            try:
                HL = calculate_slope(sx, sy)
            except ValueError:
                HL = 0
            if HookLoad[i] < MinHookLoad:
                c = 4
            elif HookLoad[i] > MinHookLoad and HL > MinHookLoadRate:
                c = 6
            elif HookLoad[i] > MinHookLoad and abs(HL) > MinHookLoadRate > HL:
                c = 7

            if a == 3 and b == 10 and c == 4:
                a = b = c = 0
            elif a == 1 and b == 11 and c == 6:
                state = 4
                a = b = c = 0
            else:
                state = 0
                a = b = c = 0

        if state == 4:
            sx = range(1, 1 + length, 1)
            sy = IngressFlow[i - length: i]
            try:
                IF = calculate_slope(sx, sy)
            except ValueError:
                IF = 0
            if IngressFlow[i] > MinIngressFlow and IF > MinIngressFlowRate:
                a = 1
            elif IngressFlow[i] > MinIngressFlow and abs(IF) > MinIngressFlowRate > IF:
                a = 2
            elif IngressFlow[i] < MinIngressFlow:
                a = 3

            sy = HookHeight[i - length: i]
            try:
                HH = calculate_slope(sx, sy)
            except ValueError:
                HH = 0
            if MaxHookHeight > HookHeight[i] > MinHookHeight and HH > MinHookHeightRate:
                b = 10
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and abs(HH) > MinHookHeightRate > HH:
                b = 11
            elif MaxHookHeight > HookHeight[i] > MinHookHeight and HH < MinHookLoadRate:
                b = 12

            sy = HookLoad[i - length: i]
            try:
                HL = calculate_slope(sx, sy)
            except ValueError:
                HL = 0
            if HookLoad[i] < MinHookLoad:
                c = 4
            elif HookLoad[i] > MinHookLoad and HL > MinHookLoadRate:
                c = 6
            elif HookLoad[i] > MinHookLoad and abs(HL) > MinHookLoadRate > HL:
                c = 7

            if a == 1 and b == 11 and c == 6:
                a = b = c = 0
            else:
                state = 0
                a = b = c
                for j in range(start, i):
                    recognition[j] = 3
    return recognition


# 计算准确度
def accuracy(prediction, test):
    labels = [0, 1, 2, 3, 4, 5, 6]
    return sklearn.metrics.precision_score(test, prediction, labels=labels, average='micro'), sklearn.metrics.f1_score(
        test, prediction, labels=labels, pos_label=1, average='micro')


def get_acc(test, train, x):
    recognition = recognize(35, 1, train, x)
    test = get_test(test)
    # recognition = correct_results(recognition, 35)
    acc, f1 = accuracy(recognition, test)
    return acc, f1


def demo_func(x):
    test_path = r'./csv/up/up_test1.csv'
    train_path = r'./csv/up/up1.csv'
    acc, f1 = get_acc(test_path, train_path, x)
    d = 1 - f1
    return d


if __name__ == '__main__':
    # 寻优效果不错，但是计算时间较长，有一部分原因是我频繁整体计算适应度值
    n_dim = 8
    lb = [0 for i in range(n_dim)]
    ub = [500 for i in range(n_dim)]
    pop_size = 100
    max_iter = 100
    sbo = SBO(n_dim=n_dim, pop_size=pop_size, max_iter=max_iter, lb=lb, ub=ub, func=demo_func)
    best_x, bext_y = sbo.run()
    plt.plot(sbo.gbest_y_hist)
    plt.show()
