# 刚体张量的等价姿态归约与接触点微分

pose 的轴为观察、七元组，字段依次为 tx、ty、tz、qw、qx、qy、qz，采用右手单位四元数，w>=0 不是物理资格约束。right-multiply 施加零件局部对称群，目标点先乘旋转后加位移。扰动在输入整体标准化后按局部旋转和平移表达。测地角在 [0,π]。contact_axis 对可能接近方向的世界坐标表示，前向采用 clearance 半空间逐点判断。误差等于置信权乘旋转角平方加接触位移残差平方，旋转测地病态门限和等价容差由请求给定。  约束每行为 (nx,ny,nz,d)，检查所有声明为必须通过的世界接触点 n·p>=d。normal 方向也可作为可选接近请求，依位姿的局部 z 轴换到世界。接触残差比较同一接触点在观察与候选位姿下的世界坐标。

采集资料的 allowed 字段包含两种夹具开口。positive 的平面位置沿世界 x 轴给出，坐标原点在零件标定处，平面偏移量保留正负号。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
