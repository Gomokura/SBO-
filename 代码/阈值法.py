# -*- coding: UTF-8-*-
# @Time : 2022/10/20 20:32
# @Author : Yao
# @File : 阈值法.py
# @Software : PyCharm
import csv

import sklearn.metrics
import os
import numpy as np
import pandas as pd
from sklearn import linear_model


class recognition(object):
    MinDepthDifference = 0.1  # 井深与钻头的最小差值(√)

    MinIngressFlow = 0.01  # 最小入口流量(√)
    IngressFlowRate = 0.005  # 入口流量变化率(√)

    MinHookLoad = 300  # 最小大钩负荷(√)
    MinHookLoadRate = 0.5  # 大钩负荷最小变化率(√)

    MinHookHeight = 1.5  # 大钩最小高度(√)
    MaxHookHeight = 35  # 大钩最大高度(√)
    MinHookHeightRate = 0.01  # 大钩高度最小变化率(√)

    DrillDepthDifference = 0.1  # 钻头深度差(√)

    ConditionResult = []  # 工况识别结果
    DataPath = ""  # 数据集地址
    step = 10  # 计算斜率步长

    def calculate_slope(self, data):
        reg = linear_model.LinearRegression()
        reg.fit(np.array(range(len(data))).reshape(-1, 1), np.array(data).reshape(-1, 1))
        slope = reg.coef_  # 斜率
        intercept = reg.intercept_  # 截距
        slope = slope[0][0]
        intercept = intercept[0]
        return slope

    def condition(self):
        self.info = pd.read_csv(self.DataPath)
        self.info['Time'] = pd.to_numeric(self.info['Time'], errors='coerce')
        self.info['井深(m)'] = pd.to_numeric(self.info['井深(m)'], errors='coerce')
        self.info['钻头深度(m)'] = pd.to_numeric(self.info['钻头深度(m)'], errors='coerce')
        self.info['平均钻压(KN)'] = pd.to_numeric(self.info['平均钻压(KN)'], errors='coerce')
        self.info['大钩负荷(KN)'] = pd.to_numeric(self.info['大钩负荷(KN)'], errors='coerce')
        self.info['大钩位置(m)'] = pd.to_numeric(self.info['大钩位置(m)'], errors='coerce')
        self.info['立压log(MPa)'] = pd.to_numeric(self.info['立压log(MPa)'], errors='coerce')
        self.info['出口流量log(%)'] = pd.to_numeric(self.info['出口流量log(%)'], errors='coerce')
        self.info['转盘转速(rpm)'] = pd.to_numeric(self.info['转盘转速(rpm)'], errors='coerce')
        self.info['入口流量log(L/s)'] = pd.to_numeric(self.info['入口流量log(L/s)'], errors='coerce')
        for index, row in self.info.iterrows():
            stage = []

            # 空井工况
            if row['钻头深度(m)'] == 0 and row['立压log(MPa)'] == 0 and row['出口流量log(%)'] == 0 and row[
                '转盘转速(rpm)'] == 0:
                self.ConditionResult.append(0)
                continue

            # 其他工况
            if row['立压log(MPa)'] == 0 and row['出口流量log(%)'] == 0 and row['转盘转速(rpm)'] == 0 and row[
                '钻头深度(m)'] != 0:
                self.ConditionResult.append(6)
                continue

            # 钻头深度与井深差
            # 有立压有入口流量有钻压且钻深与井深差距小
            if abs(row['钻头深度(m)'] - row['井深(m)']) < self.MinDepthDifference and row['平均钻压(KN)'] > 0 and \
                    row['立压log(MPa)'] > 0 and row['入口流量log(L/s)'] > 0:
                # 钻进工况
                self.ConditionResult.append(1)
                continue

            # 入口流量大于最小入口流量
            if row['入口流量log(L/s)'] > self.MinIngressFlow:
                # 入口流量变化率
                IngressFlowRate = self.calculate_slope(
                    self.info.loc[index: index + self.step - 1, '入口流量log(L/s)'].tolist()) if index < len(
                    self.info) - self.step + 1 else 0
                # 入口流量变化率小于最小入口流量变化率
                if abs(IngressFlowRate) < self.MinIngressFlow and row['立压log(MPa)'] > 0:
                    if row['平均钻压(KN)'] == 0:
                        # 循环工况
                        self.ConditionResult.append(2)
                        continue
                    # 循环工况
                    self.ConditionResult.append(2)
                elif IngressFlowRate > self.MinIngressFlow:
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
            if row['大钩负荷(KN)'] < self.MinHookLoad:
                # 大钩空载
                stage.append(4)
            # 大钩负荷大于等于最小大钩负荷
            # 表示大钩非空载，带钻柱
            else:
                # 大钩负荷变化率
                HookLoadRate = self.calculate_slope(
                    self.info.loc[index: index + self.step - 1, '大钩负荷(KN)'].tolist()) if index < len(
                    self.info) - self.step + 1 else 0
                # 大钩负荷变化率小于最小大钩负荷变化率
                if abs(HookLoadRate) < self.MinHookLoadRate:
                    # 大钩负荷稳定
                    stage.append(5)
                # 大钩负荷变化剧烈
                else:
                    if HookLoadRate > self.MinHookLoadRate:
                        # 大钩负荷升高
                        stage.append(6)
                    else:
                        # 大钩负荷降低
                        stage.append(7)

            # 大钩高度位置小于最小大钩高度
            if row['大钩位置(m)'] < self.MinHookHeight:
                # 大钩高度为最低值
                stage.append(8)
            # 大钩高度位置大于等于最小大钩高度
            else:
                if row['大钩位置(m)'] > self.MaxHookHeight:
                    # 大钩高度为最高值
                    stage.append(9)
                else:
                    # 大钩高度变化率
                    HookHeightRate = self.calculate_slope(
                        self.info.loc[index: index + self.step - 1, '大钩位置(m)']) if index < len(
                        self.info) - self.step + 1 else 0
                    if abs(HookHeightRate) > self.MinHookHeightRate:
                        # 大钩高度变化剧烈
                        if HookHeightRate > self.MinHookHeightRate:
                            # 大钩高度升高
                            stage.append(10)
                        else:
                            # 大钩高度降低
                            stage.append(11)
                    else:
                        # 大钩高度基本不变
                        stage.append(12)

            # 钻头深度差
            DrillDepthDifference = row['钻头深度(m)'] - self.info.loc[
                index - 1, '钻头深度(m)'] if index > 0 else 0
            # 钻头深度差小于最小钻头深度差
            if abs(DrillDepthDifference) < self.DrillDepthDifference:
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
                self.ConditionResult.append(3)
            # 起钻工况
            elif (3 in stage and 10 in stage and 14 in stage) or (3 in stage and 12 in stage and 13 in stage) or (
                    3 in stage and 11 in stage and 13 in stage):
                self.ConditionResult.append(4)
            # 下钻工况
            elif (3 in stage and 10 in stage and 13 in stage) or (3 in stage and 12 in stage and 13 in stage) or (
                    3 in stage and 11 in stage and 15 in stage):
                self.ConditionResult.append(5)
            else:
                if index - 1 < 0:
                    self.ConditionResult.append(0)
                else:
                    self.ConditionResult.append(self.ConditionResult[index - 1])
            if index > 0:
                self.ConditionResult[0] = self.ConditionResult[1]


def y(Path):
    with open(Path, 'r') as cvsfile:
        reader = csv.reader(cvsfile)
        column = [row[0] for row in reader]
        column = list(map(int, column))
        return column


if __name__ == "__main__":
    r = recognition()
    r.DataPath = r"./csv/up2.csv"
    r.condition()
    train_y = y(r"./csv/up_test2.csv")
    print(train_y)
    print('------------------------------------------------------------------------------------------------')
    print(r.ConditionResult)
    labels = [0, 1, 2, 3, 4, 5, 6]
    precision = sklearn.metrics.precision_score(train_y, r.ConditionResult, labels=labels, average='micro')
    print(precision)
