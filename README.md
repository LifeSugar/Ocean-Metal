# Ocean · Bali Shore

**用原生 Metal 重现巴厘岛的一次拍岸。** 从远海涌浪到礁壁上最后一缕回水，全程实时计算。

[English](Documentation/English.md) · [构建与运行](#构建与运行) · [技术笔记与复现实验](Documentation/Experiments.md) · [素材来源](Documentation/Credits.md)

![原生 Metal 渲染的礁湾，涌浪撞上右侧石灰岩，细碎的白沫向左退回外海](Documentation/Inlet.webp)

*Apple silicon · Metal 4 · Objective-C++ · Metal Shading Language · Core ML*

## 从一张照片开始

在巴厘岛拍的 IMG_4632 里，最让我想复现的是浪打完之后的几秒。白沫向左退，水下的气泡散得更慢，右侧岩壁上的水已经沿着裂隙往下淌。这三种运动如果共用一张滚动贴图，第一眼很像，第二眼就会穿帮。

| 实拍 · IMG_4632 | Metal · 机位 1 |
| :---: | :---: |
| ![实拍礁湾](Documentation/Bali-4632.jpg) | ![程序化礁湾](Documentation/Inlet.jpg) |

因此，海面的白沫、水下卷入的空气、岩壁上的水膜各自保存历史。下面两张远景还给了一个线索。离崖很远的那条白线，在浪头消失后依然能勾出回流的轮廓。

| 实拍 · IMG_4629 | 实拍 · IMG_4630 | Metal · 机位 7 |
| :---: | :---: | :---: |
| ![实拍崖顶](Documentation/Bali-4629.jpg) | ![实拍弧形泡沫线](Documentation/Bali-4630.jpg) | ![渲染崖顶](Documentation/Cliff.jpg) |

照片只用于构图、色彩和运动参考。海岸由程序生成，场景比例和海床形状是为这组镜头设计的。

## 构建与运行

需要 **macOS 26 或更高版本**、支持 Metal 4 和渲染阶段光线追踪的 Apple 芯片，以及装有 Metal Toolchain 的完整 Xcode。开发与测试设备为 Apple M5、24 GB 统一内存。仓库已包含海岸网格、岩石材质与模型权重，运行时无需联网。

```bash
git clone https://github.com/LifeSugar/Ocean-Metal.git
cd Ocean-Metal
./build.command
open .build/Ocean.app
```

也可以打开 [Ocean.xcodeproj](Ocean.xcodeproj)，选中 **Ocean** 和 **My Mac** 后按 `⌘R`。若编译器提示找不到 `metal`，先在 Xcode 的 Settings → Components 中安装 Metal Toolchain。

### 第一次打开，试试这三个镜头

1. **看回流**　按 `1` 回到拍摄角度。单击水面造浪，按 `X` 把画面切成实景和白沫覆盖率两半。拖动分界线，观察同一条泡沫纹路。
2. **看撞击**　按 `8` 靠近岩壁。按空格暂停，再按 `→` 逐帧看水滴从悬挑的岩面脱落。按空格继续。
3. **等潮水漫过礁台**　按 `9` 进入浅礁，按 `I` 打开水深曲线，按 `T` 启动潮汐。注意 A 点的水深与左下角潮位读数相差多少。

![海况参数、GPU 分项耗时与渲染模式](Documentation/Controls.png)

<details>
<summary><strong>全部操作与九个机位</strong></summary>

| 操作 | 功能 |
| --- | --- |
| `1` – `9` | 礁湾、望崖、涌浪、外海、俯瞰、暮光、崖顶、落水、浅礁 |
| `C` / `M` | 自动巡航 / 开关合成的立体声海浪 |
| `B` / `P` | 切换 4632、低潮、观潮、风暴 / 调节海况和画质 |
| `T` / `I` / `L` | 自动潮汐 / 礁台水深 / 切换日光 |
| `G` / `V` / `X` | 性能监视 / 切换诊断视图 / 拖动分屏 |
| 拖动、滚轮或捏合 | 环绕、推拉镜头 |
| `WASD` / `Q E` | 平移 / 降低、抬高焦点 |
| 单击 / `⇧` 单击 | 对近岸水面施加普通 / 强冲击 |
| 空格 / 暂停时 `→` | 暂停或继续 / 前进 1⁄60 秒 |
| `⌘S` / `H` / `F` | 存储无界面 PNG / 隐藏界面 / 全屏 |
| `R` / `?` / `Esc` | 复位 / 帮助 / 返回 |

</details>

## 一道浪怎样抵达岸边

| 环节 | 实现 | 源码入口 |
| --- | --- | --- |
| 外海 | 方向性 JONSWAP 风浪谱，三组 256² IFFT。用水平位移的雅可比行列式跟踪白浪 | [Waves.h](Shaders/Waves.h) |
| 近岸 | 96 m × 96 m 浅水域，25 cm 网格。静水重构与 HLL 通量处理干湿边界，每模拟秒 120 步 | [Basin.h](Shaders/Basin.h) |
| 浪头 | Mesh Shader 把网格投影到水面。根据速度汇聚和前后坡度重建翻卷的浪尖 | [Surface.h](Shaders/Surface.h) |
| 白水 | 768² 输运场记录泡沫与气泡。两组错相重置的流动坐标减少纹理拉伸 | [Basin.h](Shaders/Basin.h) |
| 岩壁 | 沿实际三角网格构建排水路径。水膜顺坡汇合，在悬挑处脱落 | [排水图](Source/Drainage.h) · [水膜](Shaders/Drainage.h) |
| 飞沫与水雾 | GPU 压紧活跃粒子并间接绘制，最多 196,608 颗。独立的 144 × 144 × 40 体积场承接雾气 | [Spray.h](Shaders/Spray.h) · [Mist.h](Shaders/Mist.h) |
| 光照 | 硬件光追查询岩岸遮挡和反射。折射光线在海床上累积成焦散 | [Rays.h](Shaders/Rays.h) · [Daylight.h](Shaders/Daylight.h) |
| 显示与声音 | Metal 4 命令队列、MetalFX 空间放大、4× MSAA 和 EDR。根据撞击强度与相机方位合成立体声 | [Engine.mm](Source/Engine.mm) · [SurfMix.h](Source/SurfMix.h) |

| 破碎与飞沫 | 低潮时的透光浅礁 |
| :---: | :---: |
| ![撞击](Documentation/Breakers.jpg) | ![浅礁](Documentation/Reef.jpg) |
| **风暴** | **暮光** |
| ![风暴](Documentation/Storm.jpg) | ![夕阳](Documentation/Sunset.jpg) |

## 两个可以复验的结果

### 一块礁台在水下待了多久？

锁定来浪、相机与礁台位置，只改变基准潮位。每组模拟 30 秒，每秒从浅水求解器读取 10 次水深。圆环标出的礁面高程是 +0.59 m。

![同一礁台在低潮和高潮时的画面对比，顶部数字为网格水深](Documentation/Tide.jpg)

| 基准潮位 | 水深超过 1 cm 的采样数 | 最大采样水深 |
| --- | ---: | ---: |
| −1.06 m | 0 / 300 | 0.00 m |
| +1.06 m | 297 / 300 | 1.61 m |

[查看全部 600 条记录](Documentation/Tides.csv) · [运行相同实验](Documentation/Experiments.md#潮位对照)

### 能否提前一点知道浪在哪里破碎？

![左侧为实景，右侧青色为当前撞击场，橙色为模型预测](Documentation/Forecast.png)

右侧的**青色**表示当前破碎与撞击强度，**橙色**是模型根据流场预测的约 167 ms 后的结果。预测只帮助决定飞沫何时出现，关掉预测仍可运行完整的浅水模拟。

本机在两组留出的模拟序列上，预测区域与目标区域的交并比分别为 **0.865 和 0.820**。直接沿用当前帧时为 0.644 和 0.359。模型由模拟数据训练，Core ML 采用 CPU 与 Neural Engine 策略，实际调度交给系统。[训练与评测细节](Documentation/Experiments.md#撞击预测)

## 适用范围

本项目研究实时图形表现。浅水方程描述深度平均流动，翻卷浪尖、回流表层、水雾与岩壁水膜采用视觉近似。演示潮周期压缩到约 84 秒。画面和采样数据不能用于推断巴厘岛真实潮汐或海岸安全。

[技术参考与素材署名](Documentation/Credits.md) · [渲染影片、验证数值与测量性能](Documentation/Experiments.md)
