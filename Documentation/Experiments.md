# 实验与复现

[返回首页](../README.md) · [English](English.md) · [参考资料](Credits.md)

下面的命令都在仓库根目录执行。工具和应用使用相同的 [Metal 着色器入口](../Shaders/Ocean.metal)、[资源编译脚本](../Tools/Resources.sh) 和 [Engine](../Source/Engine.mm)。生成物默认保存在 `.build`。测试工具中的机位编号从 0 开始，应用内从 1 开始。

## 生成参考帧

```bash
Tools/probe.sh
.build/probe -w 1600 -h 1200 -p 108 --aa 4 --warm 15 -t 5.75 -n 91 -o .build/inlet
.build/probe -w 1080 -h 1440 -p 88 --aa 4 --warm 15 -t 5.75 -n 91 -i 6 -o .build/cliff
```

首帧从 5.75 秒开始，随后以 60 Hz 推进 90 帧。静帧对应 7.25 秒。飞沫并行写入顺序、异步推理完成时间和不同 GPU 的浮点差异可能造成局部变化。

在 [Compare.mm](../Tools/Compare.mm) 中，Vision 把 4∶3 参考画面与模拟序列分别缩放到 640 × 480，估计光流并减去两块岩石区域的中位平移。取礁湾区域按画面宽度归一化，比较约 3 秒的回流水纹。

| 屏幕量 | 实拍 Live 片段 | 模拟片段 |
| --- | ---: | ---: |
| 光流速率中位数，画宽/秒 | 4.96% | 4.89% |
| 速率 P90，画宽/秒 | 9.54% | 6.82% |
| 水平方向中位数，负值向左 | −4.78% | −4.56% |
| 亮度达到 195 的像素占比 | 43.5% | 32.9% |

中位运动接近，快速水纹和大片白水仍有差距。这是调参时选定片段的屏幕空间对比，不能推导真实流速。亮度阈值也只用作白水的粗略指标。原始 Live 视频未发布，可以用自己的 4∶3 素材运行同一工具。

```bash
Tools/probe.sh compare
.build/probe -w 960 -h 720 -p 90 --aa 4 --warm 15 -t 5.75 -n 181 --every 6 -o .build/flow
.build/compare .build/flow-*.png
```

## 潮位对照

```bash
.build/probe -w 480 -h 300 -p 44 --tides .build/tides.csv
```

[原始采样表](Tides.csv) 每组 300 行，时间从 0 到 29.9 秒。两次运行各预热 15 秒，关闭预测，固定涌浪与风浪倍率，只改变基准水位。A 点位于 XZ 坐标 (7.125 m, 4.125 m)。程序将仪表反馈与直接读回的 GPU 守恒量逐项核对。

| 字段 | 含义 |
| --- | --- |
| `datum_m`、`elapsed_s` | 基准潮位、相对起始时刻 |
| `volume_m3`、`wet_m2` | 计算域总水量、水深超过 1 cm 的面积 |
| `reef_wet_m2` | 指定礁台矩形内，高程在 (0, 1.5] m 且水深超过 1 cm 的面积 |
| `ledge_depth_m`、`ledge_speed_mps` | A 点网格水深、正则化后的深度平均流速大小 |
| `impact`、`particles` | 相机附近的合成音频撞击信号、活跃粒子数 |

![浅礁上的 A 点和最近 20 秒的水深](Gauge.png)

应用里的自动潮汐在基准面上增加 0.87 sin(0.075 t) 米。水量通过边界松弛区调整，域内的干湿由浅水求解器更新。岩石网格有悬挑，浅水网格每列只存一个海床高程，画面上薄薄的湿痕与仪表读数可能不同。

## 数值和界面检查

```bash
MTL_DEBUG_LAYER=1 .build/probe -w 833 -h 521 --aa 4 -p 104 --validate
./build.command
MTL_DEBUG_LAYER=1 .build/Ocean.app/Contents/MacOS/Ocean --check-app .build/smoke
```

[数值检查](../Tools/Checks.h) 在 Apple M5 上的一次结果如下。

- 在 −1.25、0、+1.25 m 三个基准面做静湖试验。6 秒后最大水深偏差为 4.77 × 10⁻⁷ m，静水没有生成白沫。
- 每个频带取 9 个空间点，在两个时刻独立计算双精度直接傅里叶求和。与 GPU 输出相比，最大单通道位移误差为 0.00012 m。
- 向水面施加瞬时冲击，施加前后的域内体积差为 0 m³。持续开边界的长期运行允许水量进出。
- [AppKit 检查](../Tools/Smoke.h) 经过缩放窗口、暂停与单步、造浪、分屏拖动、九个机位、十个显示模式、四个海况、三档画质和连续异步提交。该命令会短暂创建窗口，截图保存在指定目录。

## 撞击预测

[训练脚本](../Tools/train_forecast.py) 用当前流场预测 20 个浅水子步之后的破碎与撞击强度。8 个输入通道包括相对高度、两个速度分量、水深、到岸距离、扰动、散度和当前撞击场。取中心 32 m × 32 m，分辨率 128²，采样间隔为 4 个子步。

11 条独立序列各 456 帧。序列 0–7 构成 3,608 个训练样本，序列 8 用于选取权重。冻结模型后用序列 9 和 10 各 451 对样本进行评测。IoU 使用 0.2 阈值，在整条序列上汇总交集和并集。

| 序列 | 沿用当前帧 RMSE / IoU | 预测 RMSE / IoU | 推理 P50 |
| --- | ---: | ---: | ---: |
| 9 | 0.06845 / 0.6435 | 0.02260 / 0.8655 | 0.396 ms |
| 10 | 0.07432 / 0.3595 | 0.01915 / 0.8200 | 0.373 ms |

[Forecaster.mm](../Source/Forecaster.mm) 异步执行 Core ML 推理。Apple M5 上的计算计划将 22 个受统计的非常量算子全部列为 Neural Engine 优先。该计划表示设备偏好，实际每次推理的分配由系统决定。20 步是相对输入时刻的目标提前量，显示时会受推理与提交延迟影响。超过 22 步的结果会丢弃。

只评测仓库内权重可以跳过训练。以下命令会生成约 1.23 GiB 的模拟数据。

```bash
mkdir -p .build/data
.build/probe --record .build/data
Tools/probe.sh score
for i in 9 10; do
  .build/score ".build/data/sea$i.f16" .build/Resources/Crest.mlmodelc
done
```

可选的重训练使用 Python、NumPy、PyTorch 2.5.1 与 coremltools 8.3。在准备好的 Python 环境中运行 `python3 Tools/train_forecast.py .build/data --steps 6200`。新权重会写入 `.build/data/Crest.mlpackage`，不会自动替换应用权重。

## 帧时间

```bash
Tools/benchmark.sh
Tools/probe.sh pace
.build/pace --seconds 30 --mode 1 --csv .build/pace.csv
.build/pace --seconds 8 --mode 1 --preview --csv .build/preview.csv
```

`benchmark.sh` 比较四个机位的三档画质。计时工具的模式 0、1、2 分别是 MetalFX、原生与 4× MSAA。默认离屏运行，`--preview` 在屏幕角落显示预览，`--window` 显示较大的窗口。CSV 需要使用新文件名。

在 Apple M5、24 GB、接电、3024 × 1964 原生渲染的 30 秒离屏巡航测试里，1,800 帧 GPU 耗时的 P50 / P95 为 14.15 / 16.54 ms。另一次 8 秒缩小窗口预览提交了 480 帧，其中 478 帧获得有效呈现时间，呈现间隔 P50 / P95 为 16.67 / 16.67 ms，P99 为 25.00 ms。两组测量的对象不同，均不能保证持续全屏帧率。

## 从同一渲染器导出影片

```bash
Tools/probe.sh film
Tools/probe.sh inspect
.build/film -o .build/Bali.mp4 -w 2560 -h 1440 -p 120 --mbps 50
.build/film --layers -o .build/Layers.mp4 -w 1920 -h 1080 -p 90 --mbps 34
.build/inspect .build/Bali.mp4
.build/inspect .build/Layers.mp4
```

[Film.mm](../Tools/Film.mm) 使用固定时间步渲染九镜头正片和八段技术拆解，通过 AVFoundation 写入 H.264 与合成的双声道 AAC。影片默认 60 fps，输出路径必须是新文件。导出速度取决于硬件。
