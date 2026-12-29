# MMD to ARKit Facial Uplifter

将 MMD 表情和口型 Action 转成 ARKit 52 通道动画，支持角色标定、眼骨视线、演唱表情和镜头远近自适应。可在 Blender 内预览，也可导出给 Unity 和 Unreal Engine。

已发布的 v0.15.0 安装包 · **[下载 Blender 插件](https://github.com/vsmmvs/MMD-to-ARKit/releases/download/v0.15.0/mmd_to_arkit-v0.15.0.zip)** · **[下载面部表演 Skill](https://github.com/vsmmvs/MMD-to-ARKit/releases/download/v0.15.0/mmd-facial-performance-v0.15.0.zip)** · [版本说明](https://github.com/vsmmvs/MMD-to-ARKit/releases/tag/v0.15.0)

| 组件 | 负责什么 | 何时需要 |
| --- | --- | --- |
| [Blender 插件](mmd_to_arkit/) | 标定、求解、写入 Action、人声能量分析、景别自适应、导出 | 在 Blender 中制作动画。可以单独安装运行 |
| [面部表演 Skill](skills/mmd-facial-performance/SKILL.md) | 引导 Codex 核对人声与口型、读歌词编排情绪、处理透眉和表演问题、制作同机位对比 | 想让 Codex 协助制作或验收时使用。独立安装 |
| [命令行工具](tools/) | 构建插件包、从干声和情绪提示生成表演文件、复算统计、在 UE 中导入曲线 | 开发、离线处理或引擎集成 |

插件运行不需要 Codex、其他面部 Skill 或联网服务。人声分离、自动理解歌词、舞蹈重定向、透眉材质和视频渲染均不在插件的自动转换范围内。仓库不附带角色、动作、原曲或歌词。

## main 分支 · v0.17.0

当前源码包含 v0.16 和 v0.17 的六项表演控制。它们默认均为 0，沿用 v0.15 的表演设置。使用新控件时先在独立 Action 里对照效果。

## 在 Blender 中使用

扩展声明最低 Blender 4.4，开发验证使用 Blender 5.2。安装当前源码版时，先在仓库根目录运行 `python tools/build_zip.py`，在偏好设置中选择「从磁盘安装」，选取 `dist/mmd_to_arkit-v0.17.0.zip` 并启用扩展。GitHub 的 Source code 压缩包包含整个仓库，不能直接作为插件安装。

1. 用自己的工作流（例如 mmd_tools）导入动作。目标面部网格需要已有的 ARKit 形态键，插件不会创建缺失的网格变形。兼有 MMD 表情键时可做几何标定。
2. 在 3D 视图按 N，打开「MMD→ARKit」，自动识别或手选头部网格和主表情 Action。独立口型可指定为口型覆盖 Action。
3. 有眼骨动画时，指定舞蹈 VMD 或骨架 Action。若最终仍由眼骨驱动眼球，关闭写入 eyeLook，避免双倍转动。
4. 点击「自动标定角色形态键」，选择活力偶像、自然对话、克制二次元或强面捕预设。第一次可先选一小段，给输出 Action 起一个独立的名字。
5. 点击「生成 / 更新 ARKit 整脸动画」。更新会重写指定的输出 Action，保留手修版时请换名。通过「预览原 MMD」与「预览 ARKit」切换复核。
6. 按目标平台选择 Unity 动画、FBX、通用 JSON 或 LiveLink CSV。UE 导入脚本见 [ue_import_arkit_curves.py](tools/ue_import_arkit_curves.py)。

### 视线落定与演唱细节（v0.16）

在「表情与时序」中，选用活力偶像预设、有效眼骨视线和已标定角色后，按以下顺序在新 Action 中试调。测试时各项可先开到 1，再根据同机位回放减弱。

| 控制 | 使用条件与效果 |
| --- | --- |
| 视线落定与眼睑 | 需要眼部、自然眉眼、眼睑跟随、注视放松及有效视线。写入 eyeLook 时在双眼共同行程末端减速。保留眼骨转动时关闭写入，仍可得到眼睑响应 |
| 乐句起落 | 开启乐句情绪联动，嘴部与眼部均启用。选少量重音，使眉心先起、嘴角跟随、脸颊稍后放松。没有人声时沿用原口型的乐句线索 |
| 演唱轻重与收尾 | 选好人声文件并启用演唱联动。在换气处放松下颌和嘴唇，开启景别自适应后还会根据嘴角剩余行程控制远景增量 |

保存对比时使用独立的动作名称。详见[分阶段对照](skills/mmd-facial-performance/references/stages.md)。

### 主动注视和乐句性格（v0.17）

1. **角色眼周适配**。先重新标定目标网格。若脸颊行程弱，下眼睑会在睁眼笑时分担部分变化。旧配置缺少行程数据时跳过这一步。
2. **主动注视**。使用有效的源眼骨、自然眉眼和视线联动。启用写入 eyeLook 后双眼共同提前转向，可通过演唱 JSON 指定方向和停留时间。保留原眼骨时关闭写入，只让眼睑响应。
3. **乐句性格**。开启乐句情绪联动，指定人声文件并打开演唱表现力。按人声重音、情绪或显式标注区分不同乐句的眉眼和笑意。

可选的注视和乐句提示使用整曲秒数，详见 [表演编排与复查](skills/mmd-facial-performance/references/direction.md)。

### 远近景自适应

在「表情与时序」中开启「远近景自适应表情」。默认关闭。先确保舞蹈与相机已经能在当前场景中播放。逐帧求值会增加烘焙时间，更改相机、画幅或角色走位后请重新生成。

插件读取透视或正交相机和两眼骨中心，用实际眼距与相应深度的视野高度之比判断景别，减少侧脸造成的误判。近景保留原幅度，拉远后逐步增加嘴角、脸颊和眼睑的表现。眉心与眉尾采用慢变化，远近补偿不改眼球方向。缺少可用相机或眼骨时提示并跳过此项。

「远景增强」控制额外幅度。启用「重音笑眼」后，当远景持续笑意遇到正向演唱重音，允许短暂闭眼笑，并避开原有眨眼和单眼动作。需要严格保持原眨眼时关闭「重音笑眼」。

### 人声与情绪

可选用 16 位 PCM 人声 WAV 或配套的表演 JSON。WAV 提供能量和重音信息，JSON 还可携带手动编排的情绪。填入整首歌第 0 秒对应的场景帧，允许小数帧。演唱联动需要有效眼骨视线、启用嘴部和眼睛、自然眉眼及乐句联动，片段至少约 0.65 秒。

已有分离人声和提示文件时，可运行以下命令。具体格式和对齐方法见 [人声与情绪提示](skills/mmd-facial-performance/references/vocals.md)。

    python tools/build_vocal_score.py vocals.wav performance.json --cues cues.json

## 在 Codex 中使用 Skill

使用当前版本时，将仓库里的 `skills/mmd-facial-performance` 文件夹放入个人的 ~/.codex/skills/，或项目的 .agents/skills/。确认 SKILL.md 位于该文件夹的第一层。在新会话中可以按下面的方式调用。

> 用 $mmd-facial-performance 检查主唱第一句的口型偏移，保留眼球轨迹，比较拉远前后眉毛与嘴角的变化，输出同机位对照。

对齐与曲线检查脚本使用 Python 3.10+ 和 NumPy。视频对比需要 PATH 中可用的 FFmpeg 和 FFprobe。参阅 [表演与透眉](skills/mmd-facial-performance/references/acting.md) 和 [同机位验收](skills/mmd-facial-performance/references/review.md)。

## 测试和打包

在源码根目录使用带 NumPy 的 Python 运行。打包脚本只收集 mmd_to_arkit 目录，输出到 dist。

    python -m unittest discover -s tests
    python tools/build_zip.py

## 许可与数据

插件及配套代码沿用扩展清单的 [GPL-3.0-or-later](LICENSE)。[面捕统计预设](mmd_to_arkit/presets/ai_speak.json) 源自 Stojicic、Bosnjak、Petrovic、Jovanovic、Suzic 和 Nosek 的 [AI-SPEAK v1.0](https://doi.org/10.5281/zenodo.20310208)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注来源和改动。包含表情、眨眼、注视与音素的汇总统计，不包含个人录制。详见 [复算脚本](tools/measure_ai_speak.py)。
