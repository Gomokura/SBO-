# -*- coding: UTF-8 -*-
# @Time : 2022/11/18 20:32
# @Author : Yao
# @File : cul_slope.py
# @Software : PyCharm
from sklearn import linear_model
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


def calculate_slope(x, y):
    slope, intercept, r_value, p_value, slope_std_error = stats.linregress(x, y)
    return slope


recognition = []
idx = []


def regonize(length, step, datapath):
    data = pd.read_csv(datapath)
    data['大钩负荷(KN)'] = pd.to_numeric(data['大钩负荷(KN)'], errors='coerce')
    data['大钩位置(m)'] = pd.to_numeric(data['大钩位置(m)'], errors='coerce')
    x = data['大钩负荷(KN)'].tolist()
    y = data['大钩位置(m)'].tolist()
    for i in range(length, len(data), step):
        sx = x[i - length: i]
        sy = y[i - length: i]
        recognition.append(calculate_slope(sx, sy))


if __name__ == '__main__':
    datapath = r'./up.csv'
    regonize(40, 1, datapath)
    column = ['斜率']
    test = pd.DataFrame(columns=column, data=recognition)
    test.to_csv(r'./updata.csv')
