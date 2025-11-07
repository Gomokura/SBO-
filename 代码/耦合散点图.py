# -*- coding: UTF-8 -*-
# @Time : 2022/10/31 20:08
# @Author : Yao
# @File : 耦合散点图.py
# @Software : PyCharm
from sklearn import linear_model
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def OutputScatterPlot(ListX, ListY, cnt, savepath):
    plt.scatter(ListX, ListY, s=20, c='b')
    plt.xlabel("weight")
    plt.ylabel("location")
    plt.title(cnt)
    plt.savefig(savepath)
    plt.show()
    print(cnt)


def OutputList(step, datapath, savepath):
    data = pd.read_csv(datapath, encoding="gbk")
    data['大钩负荷(KN)'] = pd.to_numeric(data['大钩负荷(KN)'], errors='coerce')
    data['大钩位置(m)'] = pd.to_numeric(data['大钩位置(m)'], errors='coerce')
    x = data[['大钩负荷(KN)']]
    y = data[['大钩位置(m)']]
    for i in range(0, len(x) - step - 1, step):
        t = i + step
        Xtemp = x[0: t]
        Ytemp = y[0: t]
        path = savepath + str(t)
        OutputScatterPlot(Xtemp, Ytemp, t, path)


if __name__ == "__main__":
    dp = r'E:/学习/学校/科研/数据/111/Rec2006300503.csv'
    sp = r"E:/学习/学校/科研/工况了解/耦合散点图/新数据集/2006300503/"
    OutputList(10, dp, sp)
