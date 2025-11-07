# -*- coding: UTF-8 -*-
# @Time : 2023/5/24 8:46
# @Author : Yao
# @File : suc.py
# @Software : PyCharm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from sklearn import linear_model
import sklearn.metrics
from scipy import stats
import csv
import sklearn.metrics
import os
from scipy.stats import norm


# 下钻图形 5
#            →4
#   |---------------------/
# 3 |                    /  ↓1
# ↑ |                   /
#   |__________________/
#           ←2

# 起钻图形 4
#      ←3
#   |----------|
#   |          |
# 4 |          |
# ↓ |          |  ↑2
#   |       /
#   |     /
#   |  /
#   |/
#         →1


# 计算准确度
def accuracy(prediction, test):
    labels = [0, 1, 2, 3, 4, 5, 6]
    return sklearn.metrics.precision_score(test, prediction, labels=labels, average='micro')


def get_test(Path):
    with open(Path, 'r') as cvsfile:
        reader = csv.reader(cvsfile)
        column = [row[0] for row in reader]
        column = list(map(int, column))
        return column


# 处理可能出现的极端情况
def handle_less(results):
    d = 1
    while d < len(results) - 1:
        if results[d] == 4 or 5:
            cnt = 0
            i = d - 1
            j = d + 1
            while j < len(results) - 1:
                if results[j] != results[d]:
                    break
                else:
                    cnt += 1
                j += 1
            lcnt = rcnt = 0
            for dd in range(i, 0, -1):
                if results[dd] == results[i]:
                    lcnt += 1
                else:
                    break
            for dd in range(j, len(results)):
                if results[dd] == results[j]:
                    rcnt += 1
                else:
                    break
            ccnt = lcnt + rcnt if results[i] == results[j] else max(lcnt, rcnt)
            if cnt / ccnt < 0.001 or cnt < 20:
                for dd in range(d, j):
                    results[dd] = results[j]
            d = j
        else:
            d += 1
    return results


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


# 梯形识别
class Trapezoid:
    def calculate_slope(self, x, y):
        slope, intercept, r_value, p_value, slope_std_error = stats.linregress(x, y)
        return slope

    # Mann-Kendall趋势检验
    def mk(self, data, alpha=0.05):  # 0<alpha<0.5 1-alpha/2为置信度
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

    # 判断是否符合形状，1符合，0不符合
    def judge_slope(self, x, y, flag):
        # 下钻斜边
        if flag == 1:
            return self.mk(y) == -1
        # 下钻下横边
        elif flag == 2:
            return self.mk(x) == -1
        # 下钻竖边
        elif flag == 3:
            return self.mk(y) == 1
        # 下钻上横边
        elif flag == 4:
            return self.mk(x) == 1

        # 起钻斜边
        elif flag == -1:
            return self.mk(x) == 1
        # 起钻右竖边
        elif flag == -2:
            return self.mk(y) == 1
        # 起钻横边
        elif flag == -3:
            return self.mk(x) == -1
        # 起钻左竖边
        elif flag == -4:
            return self.mk(y) == -1

        # 接单根下横边
        elif flag == 10:
            return self.mk(x) == -1
        # 接单根左竖边
        elif flag == 20:
            return self.mk(y) == 1
        # 接单根上横边
        elif flag == 30:
            return self.mk(x) == 1
        # 接单根右竖边
        elif flag == 40:
            return self.mk(y) == -1

    def recognize(self, length, step, datapath, x):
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
        data['大钩负荷(KN)'] = pd.to_numeric(data['大钩负荷(KN)'], errors='coerce')
        data['大钩位置(m)'] = pd.to_numeric(data['大钩位置(m)'], errors='coerce')
        x = data['大钩负荷(KN)'].tolist()
        y = data['大钩位置(m)'].tolist()
        for i in range(0, len(x)):
            recognition.append(0)
        state = 0
        start = 0
        flag = 0
        change_period = 0
        i = 0
        while i < len(data):
            sx = x[i - length: i]
            sy = y[i - length: i]
            try:
                slope = self.calculate_slope(sx, sy)
            except ValueError:
                slope = 0
                i += step
                continue
            # 状态0
            if state == 0:
                # 出现接单根横边
                if jie_horizontal_zuo >= slope >= jie_horizontal_you:
                    # 进入状态10
                    state = 10
                    # 记录可能开始接单根的时间点
                    start = i
                    i += step
                    continue
                # 出现起钻斜边，表示此时可能可似起钻
                if up_slope_zuo >= slope >= up_slope_you and self.judge_slope(sx, sy, -1):
                    # 进入状态-1
                    state = -1
                    # 记录可能开始起钻的时间点
                    start = i
                    i += step
                    continue
                # 其出现下钻斜边，此时表示可能开始下钻
                elif down_slope_zuo >= slope >= down_slope_you and self.judge_slope(sx, sy, 1):
                    # 进入状态1
                    state = 1
                    # 记录可能开始下钻的时间点
                    start = i
                    i += step
                    continue
                else:
                    i += step
                    continue

            # 状态1下钻
            if state == 1:
                # 状态1且出现横边
                if down_horizontal_down_zuo >= slope >= down_horizontal_down_you and self.judge_slope(sx, sy, 2):
                    # 进入状态2
                    state = 2
                    i += step
                    continue
                # 还在斜边状态
                elif down_slope_zuo >= slope >= down_slope_you and self.judge_slope(sx, sy, 1):
                    i += step
                    continue
                # 状态1且在改变过程中
                elif down_slope_you > slope > down_horizontal_down_zuo:
                    i += step
                    change_period += step
                    if change_period > 50:
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                # 状态1出现错误
                else:
                    if flag == 1:
                        for j in range(start, i):
                            recognition[j] = 5
                        flag = 0
                    # 清空当前状态
                    else:
                        i = start
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态2
            if state == 2:
                # 状态2且出现竖边
                if (slope <= down_vertical_zuo or slope >= down_vertical_you) and self.judge_slope(sx, sy, 3):
                    # 进入状态3
                    state = 3
                    i += step
                    continue
                # 还在横边状态
                elif down_horizontal_down_zuo >= slope >= down_horizontal_down_you and self.judge_slope(sx, sy, 2):
                    i += step
                    continue
                # 状态2且在改变过程中
                elif down_horizontal_down_you > slope > down_vertical_zuo:
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 5
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                # 状态2且出现错误
                else:
                    if flag == 1:
                        for j in range(start, i):
                            recognition[j] = 5
                        flag = 0
                    # 清空当前状态
                    else:
                        i = start
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态3
            if state == 3:
                # 状态3且出现横边
                if down_horizontal_up_zuo >= slope >= down_horizontal_up_you and self.judge_slope(sx, sy, 4):
                    # 进入状态4
                    state = 4
                    i += step
                    continue
                # 还在竖边状态
                elif (slope <= down_vertical_zuo or slope >= down_vertical_you) and self.judge_slope(sx, sy, 3):
                    i += step
                    continue
                # 状态3且在改变过程中
                elif down_vertical_you > slope > down_horizontal_up_zuo:
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 5
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                # 状态3且出现错误
                else:
                    if flag == 1:
                        for j in range(start, i):
                            recognition[j] = 5
                        flag = 0
                    # 清空当前状态
                    else:
                        i = start
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态4
            if state == 4:
                # 状态4且出现斜边
                if down_slope_zuo >= slope >= down_slope_you and self.judge_slope(sx, sy, 1):
                    # 进入状态1
                    state = 1
                    flag = 1
                    # 完成转一个梯形
                    for j in range(start, i):
                        recognition[j] = 5
                    start = i
                    i += step
                    continue
                # 且还在横边
                elif down_horizontal_up_zuo >= slope >= down_horizontal_up_you and self.judge_slope(sx, sy, 4):
                    i += step
                    continue
                # 状态4在改变过程中
                elif not (down_slope_you >= slope >= down_horizontal_up_zuo):
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 5
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                # 状态4且出现错误
                else:
                    if flag == 1 or flag == 0:
                        for j in range(start, i):
                            recognition[j] = 5
                        flag = 0
                    # 清空当前状态
                    else:
                        i = start
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 起钻
            # 状态-1
            if state == -1:
                # 状态-1且出现竖边
                if slope <= up_vertical_right_zuo or slope >= up_vertical_right_you and self.judge_slope(sx, sy, -2):
                    # 进入状态2
                    state = -2
                    i += step
                    continue
                # 还在斜边状态
                elif up_slope_zuo >= slope >= up_slope_you and self.judge_slope(sx, sy, -1):
                    i += step
                    continue
                # 状态1且在改变过程中
                elif up_vertical_right_you > slope > up_slope_zuo:
                    i += step
                    change_period += step
                    if change_period > 50:
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                else:
                    if flag == 1:
                        for j in range(start, i):
                            recognition[j] = 4
                        flag = 0
                    # 清空当前状态
                    else:
                        i = start
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态-2
            if state == -2:
                # 状态-2且出现横边
                if up_horizontal_zuo >= slope >= up_horizontal_you and self.judge_slope(sx, sy, -3):
                    # 进入状态3
                    state = -3
                    i += step
                    continue
                # 还在竖边状态
                elif (slope <= up_vertical_right_zuo or slope >= up_vertical_right_you) and self.judge_slope(sx, sy,
                                                                                                             -2):
                    i += step
                    continue
                # 状态2且在改变过程中
                elif up_horizontal_you > slope > up_vertical_right_zuo:
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 4
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                # 状态2且出现错误
                else:
                    if flag == 1:
                        for j in range(start, i):
                            recognition[j] = 4
                        flag = 0
                    # 清空当前状态
                    else:
                        i = start
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态-3
            if state == -3:
                # 状态-3且出现竖边
                if (slope <= up_vertical_left_zuo or slope >= up_vertical_left_you) and self.judge_slope(sx, sy, -4):
                    # 进入状态4
                    state = -4
                    i += step
                    continue
                # 还在横边状态
                elif up_horizontal_zuo >= slope >= up_horizontal_you and self.judge_slope(sx, sy, -3):
                    i += step
                    continue
                # 状态3且在改变过程中
                elif up_vertical_left_you > slope > up_horizontal_zuo:
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 4
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                # 状态3且出现错误
                else:
                    if flag == 1:
                        for j in range(start, i):
                            recognition[j] = 4
                        flag = 0
                    # 清空当前状态
                    else:
                        i = start
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态4
            if state == -4:
                # 状态4且出现斜边
                if down_slope_zuo >= slope >= down_slope_you and self.judge_slope(sx, sy, -1):
                    # 进入状态-1
                    state = -1
                    flag = 1
                    # 完成转一个梯形
                    for j in range(start, i):
                        recognition[j] = 4
                    start = i
                    i += step
                    continue
                # 且还在竖边
                elif (slope <= up_vertical_left_zuo or slope >= up_vertical_left_you) and self.judge_slope(sx, sy, -4):
                    i += step
                    continue
                # 在转化过程中
                elif not (up_vertical_left_you > slope > up_slope_zuo):
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 4
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                # 状态-4且出现错误
                else:
                    if flag == 1 or flag == 0:
                        for j in range(start, i):
                            recognition[j] = 4
                        flag = 0
                    # 清空当前状态
                    else:
                        i = start
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态10 接单根横边
            if state == 10:
                # 出现竖边
                if jie_vertical_zuo >= slope or slope >= jie_vertical_you:
                    # 进入状态20
                    state = 20
                    i += step
                    continue
                # 还在横边
                elif jie_horizontal_zuo >= slope >= jie_horizontal_you:
                    i += step
                    continue
                # 转化过程中
                elif not (jie_vertical_you > slope > jie_horizontal_zuo):
                    i += step
                    change_period += step
                    if change_period > 50:
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                else:
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态20 接单根竖边
            if state == 20:
                # 出现横边
                if jie_horizontal_zuo >= slope >= jie_horizontal_you:
                    # 进入状态30
                    state = 30
                    i += step
                    continue
                # 还在竖边
                elif jie_vertical_zuo >= slope or slope >= jie_vertical_you:
                    i += step
                    continue
                # 转化过程中
                elif not (jie_horizontal_you > slope > jie_vertical_zuo):
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 3
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                else:
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态30 接单根横边
            if state == 30:
                # 出现竖边
                if jie_vertical_zuo >= slope or slope >= jie_vertical_you:
                    state = 40
                    i += step
                    continue
                # 还在横边
                elif jie_horizontal_zuo >= slope >= jie_horizontal_you:
                    i += step
                    continue
                # 转化过程中
                elif not (jie_vertical_you > slope > jie_horizontal_zuo):
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 3
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                else:
                    state = 0
                    change_period = 0
                    i += step
                    continue

            # 状态40 接单根竖边
            if state == 40:
                # 出现横边，完成一个接单根工况
                if jie_horizontal_zuo >= slope >= jie_horizontal_you:
                    state = 0
                    for j in range(start, i):
                        recognition[j] = 3
                    i += step
                    continue
                # 还在竖边
                elif jie_vertical_zuo >= slope or slope >= jie_vertical_you:
                    i += step
                    continue
                # 转化过程中
                elif not (jie_horizontal_you > slope > jie_horizontal_zuo):
                    i += step
                    change_period += step
                    if change_period > 50:
                        for dd in range(start, i):
                            recognition[dd] = 3
                        i = start + 1
                        state = 0
                        flag = 0
                        change_period = 0
                    continue
                else:
                    state = 0
                    change_period = 0
                    i += step
                    continue
            i += step

        if state != 0 and state ** 2 != 1:
            for i in range(start, len(data)):
                recognition[i] = 5 if state in (1, 2, 3, 4) else 4
        return recognition


# 阈值法识别
class Threshold:
    # 计算斜率
    def calculate_slope(self, data):
        reg = linear_model.LinearRegression()
        reg.fit(np.array(range(len(data))).reshape(-1, 1), np.array(data).reshape(-1, 1))
        slope = reg.coef_  # 斜率
        intercept = reg.intercept_  # 截距
        slope = slope[0][0]
        intercept = intercept[0]
        return slope

    # 阈值法
    def condition(self, DataPath, x):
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
        length = x[9]  # 计算斜率步长
        try:
            info = pd.read_csv(DataPath, encoding="gbk")
        except UnicodeDecodeError:
            info = pd.read_csv(DataPath, encoding="utf-8")
        info['Time'] = pd.to_numeric(info['Time'], errors='coerce')
        info['井深(m)'] = pd.to_numeric(info['井深(m)'], errors='coerce')
        info['钻头深度(m)'] = pd.to_numeric(info['钻头深度(m)'], errors='coerce')
        info['平均钻压(KN)'] = pd.to_numeric(info['平均钻压(KN)'], errors='coerce')
        info['大钩负荷(KN)'] = pd.to_numeric(info['大钩负荷(KN)'], errors='coerce')
        info['大钩位置(m)'] = pd.to_numeric(info['大钩位置(m)'], errors='coerce')
        info['立压log(MPa)'] = pd.to_numeric(info['立压log(MPa)'], errors='coerce')
        info['出口流量log(%)'] = pd.to_numeric(info['出口流量log(%)'], errors='coerce')
        info['转盘转速(rpm)'] = pd.to_numeric(info['转盘转速(rpm)'], errors='coerce')
        info['入口流量(L/s)'] = pd.to_numeric(info['入口流量(L/s)'], errors='coerce')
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
                '立压log(MPa)'] > 0 and row['入口流量(L/s)'] > 0:
                # 钻进工况
                ConditionResult[index] = 1
                continue

            # 抛弃前面时间窗口大小个数据不计算斜率
            if index < length:
                continue

            # 入口流量大于最小入口流量
            if row['入口流量(L/s)'] > MinIngressFlow:
                # 入口流量变化率
                IngressFlowRate = self.calculate_slope(info.loc[index - length: index + 1, '入口流量(L/s)'].tolist())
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
                HookLoadRate = self.calculate_slope(info.loc[index - length: index + 1, '大钩负荷(KN)'].tolist())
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
                    HookHeightRate = self.calculate_slope(info.loc[index - length: index + 1, '大钩位置(m)'])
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
                if ConditionResult[index - 1] in [0, 1, 2, 6]:
                    ConditionResult[index] = 2
                else:
                    ConditionResult[index] = ConditionResult[index - 1]
        return ConditionResult


# 检查
def check(results, left, right):
    lcnt = rcnt = 0
    for i in range(left, 0, -1):
        if results[i] == results[left]:
            lcnt += 1
        else:
            break
    for i in range(right, len(results)):
        if results[i] == results[right]:
            rcnt += 1
        else:
            break
    ccnt = lcnt + rcnt if results[left] == results[right] else max(lcnt, rcnt)
    if (right - left + 1) / ccnt < 0.05:
        for i in range(left, right):
            results[i] = results[left] if lcnt < rcnt else results[right]
    return results


# 合并识别
def Unite(re1, re2):
    recognition_list = []
    pre = -1
    for i in range(0, len(re1)):
        if re1[i] == re2[i]:
            pre = re1[i]
            recognition_list.append(re1[i])
        else:
            if re1[i] in [0, 1, 2, 6]:
                recognition_list.append(re1[i])
                pre = re1[i]
            elif re1[i] == 3 and re2[i] == 0:
                recognition_list.append(re1[i])
                pre = re1[i]
            elif (re1[i] == 3 or re1[i] == 4) and pre == 3:
                recognition_list.append(3)
                pre = 3
            elif re1[i] == 3 and (pre == 1 or pre == 2) and (re2[i] == 5 or re2[i] == 4):
                recognition_list.append(3)
                pre = 3
            else:
                recognition_list.append(re2[i])
                pre = re2[i]
    i = 1
    while i < len(recognition_list) - 1 and recognition_list[i] != recognition_list[0]:
        i += 1
    while i < len(recognition_list) - 1:
        l = i - 1
        r = i + 1
        while r < len(recognition_list) - 1:
            if recognition_list[i] == recognition_list[r]:
                r += 1
            else:
                break
        recognition_list = check(recognition_list, l, r)
        i = r
    return recognition_list


def handle(results):
    results[0] = results[1]
    i = 0
    while i < len(results):
        if results[i] not in [3, 4, 5]:
            i += 1
            continue
        cnt3 = cnt4 = cnt5 = 0
        j = i
        while j < len(results):
            if results[j] not in [3, 4, 5]:
                break
            if results[j] == 3:
                cnt3 += 1
            elif results[j] == 4:
                cnt4 += 1
            elif results[j] == 5:
                cnt5 += 1
            j += 1

        def statistic(results, i, j):
            count_dict = {3: 0, 4: 0, 5: 0}
            r = (j - i) // 10 if (j - i) > 10 else 0
            for item in results[i:i + r + 1]:
                if item in count_dict:
                    count_dict[item] += 1
                else:
                    count_dict[item] = 1
            max_count = 0
            most_common = None
            for item, count in count_dict.items():
                if count > max_count:
                    max_count = count
                    most_common = item
            return most_common

        pre = statistic(results, i, j)
        cnt = cnt3 + cnt4 + cnt5
        for d in range(i, j):
            try:
                if cnt4 / cnt < 0.3 and cnt < 1500:
                    results[d] = 3
                elif cnt5 / cnt > 0.3 and pre == 5 and cnt < 1500:
                    results[d] = 3
                elif cnt4 / cnt > 0.45 and cnt < 1500:
                    results[d] = 4
                else:
                    results[d] = 3 if (cnt3 > cnt4 and cnt3 > cnt5) else (4 if (cnt4 > cnt3 and cnt4 > cnt5) else 5)
            except ZeroDivisionError:
                results[d] = 3 if (cnt3 > cnt4 and cnt3 > cnt5) else (4 if (cnt4 > cnt3 and cnt4 > cnt5) else 5)
        i = j
    results[0] = results[1]
    return results


# 写入csv
def write_csv(result, path):
    result = list(map(lambda x: [x], result))
    f1 = open(path, 'w', newline="")
    csv_write = csv.writer(f1)
    for data in result:
        csv_write.writerow(data)
    f1.close()


if __name__ == '__main__':
    threshold = Threshold()
    # train_path = r"G:\学习\科研\数据\111\Rec2006291009.csv"
    # train_path = r"E:\program file(x86)\project\工况识别\csv\jie\jie.csv"
    # train_path = r"E:\program file(x86)\pycharm\关系\数据\Rec1811031432.csv"  # 接单根数据集
    train_path = r'./csv/down/down1.csv'
    test_path = r'./csv/down/down_test1.csv'
    # test_path = r'E:\program file(x86)\project\工况识别\csv\jie\jie_test.csv'
    test = get_test(test_path)
    x = [2.45240286e-01, 1.53321564e-01, 6.51335232e-02, 300,
         7.47433354e-01, 1.5, 35, 1.20129655e-01,
         1.62397371e-01, 20]
    recognition1 = threshold.condition(train_path, x)
    print(recognition1)
    recognition1 = handle_less(recognition1)
    print(recognition1)
    trapezoid = Trapezoid()
    x = [2.63823889, -1.22163172, 2.70066099, -0.76321839, -1.96321717, -2.8072773, 0.81127697, -0.87252804, 1.30414409,
         0.09385573, -2.06653517, -2.05836141, 3.23514693, 0.5938165, 2.33840449, 0.82033646, -0.0108938, 1.7826422,
         -1.84745925, -0.22146186]
    # multiple = (2187.18 - 102) / (35.47 - 2.76) * (35.44 - 5.26) / (2714.62 - 121.78)
    # for i in range(len(x)):
    #     x[i] *= multiple
    recognition2 = trapezoid.recognize(35, 1, train_path, x)
    print(recognition2)
    # save_path = r'G:\学习\科研\数据\111\111\t13.csv'
    # write_csv(recognition2, save_path)
    recognition2 = handle_less(recognition2)
    print(recognition2)
    # save_path = r'G:\学习\科研\数据\111\111\t12.csv'
    # write_csv(recognition2, save_path)
    recognition2 = correct_results(recognition2, 35)
    print(recognition2)
    recognition = Unite(recognition1, recognition2)
    print(recognition)
    recognition = handle(recognition)
    print(recognition)
    # save_path = r'G:\学习\科研\数据\111\111\t11.csv'
    # write_csv(recognition, save_path)
    print(accuracy(recognition, test))
