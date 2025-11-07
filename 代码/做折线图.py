# -*- coding: UTF-8 -*-
# @Time : 2024/4/6 20:09
# @Author : Yao
# @File : 做折线图.py
# @Software : PyCharm
from mpl_toolkits.axisartist.parasite_axes import HostAxes, ParasiteAxes
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.figure(figsize=(16, 8))
fig = plt.figure(1)
ax_c1 = HostAxes(fig, [0.25, 0.05, 0.7, 0.9])  # 用[left, bottom, weight, height]的方式定义axes，0 <= l,b,w,h <= 1

# parasite addtional axes, share x
ax_c2 = ParasiteAxes(ax_c1, sharex=ax_c1)
ax_oi = ParasiteAxes(ax_c1, sharex=ax_c1)
ax_pf = ParasiteAxes(ax_c1, sharex=ax_c1)
ax_sp = ParasiteAxes(ax_c1, sharex=ax_c1)
ax_hh = ParasiteAxes(ax_c1, sharex=ax_c1)
ax_zy = ParasiteAxes(ax_c1, sharex=ax_c1)
ax_zc = ParasiteAxes(ax_c1, sharex=ax_c1)

# append axes
ax_c1.parasites.append(ax_c2)
ax_c1.parasites.append(ax_oi)
ax_c1.parasites.append(ax_pf)
ax_c1.parasites.append(ax_sp)
ax_c1.parasites.append(ax_hh)
ax_c1.parasites.append(ax_zy)
ax_c1.parasites.append(ax_zc)
ax_c1.set_ylim(0, 6)

# invisible right axis of ax_cof
ax_c1.axis['right'].set_visible(False)
ax_c1.axis['top'].set_visible(False)
ax_c1.axis['left'].set_visible(True)
'''ax_c2.axis['left'].major_ticklabels.set_visible(True)
ax_c2.axis['left'].label.set_visible(True)
ax_c2.axis['left'] = c2_axisline(loc='left', axes=ax_hh, offset=(-160,0))'''
# set label for axis
ax_c1.set_ylabel('Drilling conditions')
ax_c2.set_ylabel('IFD(L/s)')
ax_oi.set_ylabel('WOH(KN)')
ax_pf.set_ylabel('OFD(L/s)')
ax_sp.set_ylabel('SPP(MPa)')
ax_hh.set_ylabel('HKH(m)')
ax_zy.set_ylabel('WOB(KN)')
ax_zc.set_ylabel('|DDB-MDH|(m)')

c2_axisline = ax_c2.get_grid_helper().new_fixed_axis
oi_axisline = ax_oi.get_grid_helper().new_fixed_axis
pf_axisline = ax_pf.get_grid_helper().new_fixed_axis
sp_axisline = ax_sp.get_grid_helper().new_fixed_axis
hh_axisline = ax_hh.get_grid_helper().new_fixed_axis
zy_axisline = ax_zy.get_grid_helper().new_fixed_axis
zc_axisline = ax_zc.get_grid_helper().new_fixed_axis

ax_oi.axis['right2'] = oi_axisline(loc='left', axes=ax_oi, offset=(-310, 0))
ax_zy.axis['right6'] = zy_axisline(loc='left', axes=ax_zy, offset=(-260, 0))
ax_zc.axis['right7'] = zc_axisline(loc='left', axes=ax_zc, offset=(-220, 0))
ax_pf.axis['right3'] = pf_axisline(loc='left', axes=ax_pf, offset=(-90, 0))
ax_sp.axis['right4'] = sp_axisline(loc='left', axes=ax_sp, offset=(-140, 0))
ax_hh.axis['right5'] = sp_axisline(loc='left', axes=ax_hh, offset=(-180, 0))
ax_c2.axis['right'] = c2_axisline(loc='left', axes=ax_c2, offset=(-40, 0))

fig.add_axes(ax_c1)
# datapath = r'./csv/Rec2006291009 - 副本.csv'  # 下钻 1500-7500
# datapath = r'./csv/Rec2006291715 - 副本.csv'  # 起钻 2000-8000
datapath = r'./csv/jie - 副本.csv'  # 接单根 0-6000
try:
    df = pd.read_csv(datapath, encoding="gbk")
except UnicodeDecodeError:
    df = pd.read_csv(datapath, encoding="utf-8")
x = []
for i in range(len(df)):
    x.append(i)
y = abs(df['井深(m)'] - df['钻头深度(m)'])

curve_cof, = ax_c1.plot(x[:6000], df['工况'][:6000], color='darkslategray')
curve_temp, = ax_c2.plot(x[:6000], df['入口流量(L/s)'][:6000], color='skyblue')
curve_load, = ax_pf.plot(x[:6000], df['FDT101(L/s)'][:6000], color='lightpink')
curve_cp, = ax_oi.plot(x[:6000], df['大钩负荷(KN)'][:6000], color='darkseagreen')
curve_wear, = ax_sp.plot(x[:6000], df['PT103(MPa)'][:6000], color='darkkhaki')
curve_hh, = ax_hh.plot(x[:6000], df['大钩位置(m)'][:6000], color='burlywood')
curve_zy, = ax_zy.plot(x[:6000], df['平均钻压(KN)'][:6000], color='PaleTurquoise')
curve_zc, = ax_zc.plot(x[:6000], y[:6000], color='Lavender')

# ax_c2.set_ylim(0, 20)
# ax_hh.set_ylim(0, 40)
# ax_pf.set_ylim(0, 20)
# ax_sp.set_ylim(0, 30)
# ax_oi.set_ylim(0, 3000)
# ax_zc.set_ylim(0, 25)
# ax_zy.set_ylim(0, 1400)

# 轴名称，刻度值的颜色
ax_c1.axis['left'].label.set_color('darkslategray')
ax_c2.axis['right'].label.set_color('skyblue')
ax_oi.axis['right2'].label.set_color('darkseagreen')
ax_pf.axis['right3'].label.set_color('lightpink')
ax_sp.axis['right4'].label.set_color('darkkhaki')
ax_hh.axis['right5'].label.set_color('burlywood')
ax_zy.axis['right6'].label.set_color('PaleTurquoise')
ax_zc.axis['right7'].label.set_color('Lavender')

plt.rcParams["font.sans-serif"] = ["SimHei"]  # 设置中文字体
plt.rcParams["axes.unicode_minus"] = False  # 该语句解决图像中的“-”负号的乱码问题
# 显示图形
plt.show()
