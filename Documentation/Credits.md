# 参考资料与素材来源

[返回首页](../README.md) · [实验与命令](Experiments.md)

## 影像与资产

- [IMG_4632](Bali-4632.jpg)、[IMG_4629](Bali-4629.jpg) 和 [IMG_4630](Bali-4630.jpg) 为项目作者提供的巴厘岛实拍参考。本仓库仅收录去除位置、设备等元数据的缩小副本。原始照片、Live 视频和录音均不随应用分发。照片版权归原作者所有。
- 其余海岸画面与动图由本项目渲染。海岸几何由 [Coast.cpp](../Tools/Coast.cpp) 生成，树木与建筑由 [Headlands.h](../Source/Headlands.h) 生成。音频由 [SurfMix.h](../Source/SurfMix.h) 合成。
- 岩石材质采用 Poly Haven 的 [Rock 06](https://polyhaven.com/a/rock_06) 与 [Seaside Rock](https://polyhaven.com/a/seaside_rock)。每套包含 2K 漫反射、ARM 和 OpenGL 法线贴图，按 [Poly Haven 的 CC0 许可](https://polyhaven.com/license) 提供。CC0 仅适用于这些素材。
- [Crest.mlpackage](../Tools/Crest.mlpackage) 是用本仓库浅水求解器输出的数据训练的撞击预测模型。照片未参与训练。模型名称中的 Crest 指浪峰，与下列同名海洋系统没有依赖关系。

## 技术阅读

| 主题 | 参考资料 | 在本项目中关注的问题 |
| --- | --- | --- |
| 远海波谱 | [Tessendorf · Simulating Ocean Water, SIGGRAPH 2001](https://www.cg.tuwien.ac.at/courses/Rendering/Tessendorf_SIGGRAPH_Slides2001.pdf) · [EncinoWaves](https://github.com/blackencino/EncinoWaves) | 频谱演化、方向性和水平位移 |
| 白浪 | [Dupuy & Bruneton · Real-time Animation and Rendering of Ocean Whitecaps, SIGGRAPH Asia 2012](https://doi.org/10.1145/2407746.2407761) | 压缩产生白浪与尺度变化 |
| 湿干边界 | [Audusse 等 · A Fast and Stable Well-Balanced Scheme with Hydrostatic Reconstruction](https://publications.imp.fu-berlin.de/478/1/file_2004_siam.pdf) | 地形变化时静水如何保持平衡 |
| 局部翻卷 | [Guerrilla · Water Rendering in Horizon Forbidden West, SIGGRAPH 2022](https://advances.realtimerendering.com/s2022/SIGGRAPH2022-Advances-Water-Malan.pdf) | 从波前构造可控的翻卷外形 |
| 近岸交互 | [GDC 2023 · Open World Water Rendering and Real-Time Simulation](https://www.gdcvault.com/play/1028915/Advanced-Graphics-Summit-Open-World) · [SIGGRAPH 2019 Advances in Real-Time Rendering](https://advances.realtimerendering.com/s2019/) | 如何组织局部水体模拟、交互和泡沫历史 |
| 远近过渡 | [GDC 2017 · From Shore to Horizon](https://media.gdcvault.com/gdc2017/Presentations/Longchamps_Nicolas_ShoreToHorizon_NOTES.pdf) | 同一视野内的海岸和远景层次 |
| 云与天光 | [Guerrilla · The Real-Time Volumetric Cloudscapes of Horizon Zero Dawn](https://www.guerrilla-games.com/read/the-real-time-volumetric-cloudscapes-of-horizon-zero-dawn) | 密度场、光照与积分 |
| Apple GPU | [Metal 4](https://developer.apple.com/videos/play/wwdc2025/254/) · [Mesh Shaders](https://developer.apple.com/videos/play/wwdc2022/10162/) · [M5 GPU](https://developer.apple.com/videos/play/tech-talks/111431/) | 驻留集合、并行工作分配和瞬态附件 |

这些资料是设计参考。项目采用自己的场景、着色器和简化模型，各项实现及误差范围见[实验说明](Experiments.md)。
