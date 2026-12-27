# loopfinder — C++ 音频循环点检测库

以**听感优先**为目标的 C++ 音频循环点检测库（参考 PyMusicLooper 算法思想并做原生多声道无缝衔接优化），编译为 `libloopfinder.so` / `loopfinder.dll`，通过 C API 或 JNI 供桌面端与 Android 调用。

核心目标：在移动端可接受的运行时和低内存占用下，自动找到结构自然、响度平顺、立体声接缝零爆音的高质量循环点。

## 目录结构

```
loopfinder/
├── CMakeLists.txt                  # 顶层构建配置
├── include/loopfinder/             # 公共头文件
│   ├── common.h                    # 数据结构 (PCMData, LoopPoint, STFTResult)
│   ├── audio_decoder.h             # 音频解码接口 (dr_libs / stb_vorbis，保留原始多声道 PCM)
│   ├── stft.h                      # SIMD STFT (PFFFT SSE/NEON + OpenMP)
│   ├── hpss.h                      # 可选谐波/打击乐分离 (默认关闭)
│   ├── chroma.h                    # 稀疏 Chroma 色度特征提取 (OpenMP)
│   ├── beat_detector.h             # 自研零依赖节拍与 BPM 跟踪器 (Ellis DP + 自相关)
│   ├── loop_finder.h               # 核心循环查找、听感评分与多声道无缝细化
│   └── loopfinder_api.h            # 线程安全 C API (FFI / CGo / Python ctypes 友好)
├── src/
│   └── ...
├── jni/
│   └── jni_main.cpp                # Android JNI 入口点
├── test/
│   └── test_main.cpp               # 桌面端测试 CLI
└── third_party/                    # 第三方库源码 (全部为 MIT / BSD / FFTPACK / Public Domain 宽松协议)
    ├── dr_wav.h, dr_flac.h, dr_mp3.h
    ├── stb_vorbis.c, stb_vorbis_impl.c
    └── pffft.h, pffft.c
```

## 第三方库依赖

| 库 | 所需文件 | 协议 | 来源 |
|---|---|---|---|
| **dr_libs** | `dr_wav.h`, `dr_flac.h`, `dr_mp3.h` | Public Domain / MIT-0 | https://github.com/mackron/dr_libs |
| **stb** | `stb_vorbis.c` | Public Domain / MIT | https://github.com/nothings/stb |
| **PFFFT** | `pffft.h`, `pffft.c` | FFTPACK (BSD-like) | https://github.com/surge-synthesizer/pffft |

完整第三方许可证与二进制分发声明见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

## 构建

### 桌面端 (测试用)

```bash
cmake -B build -DBUILD_FOR_ANDROID=OFF -DBUILD_TEST=ON
cmake --build build --config Release
```

测试可执行文件:

```bash
build/Release/loopfinder_test.exe path/to/audio.flac
```

常用测试参数:

```bash
# 指定返回前 N 个候选（默认 5）
build/Release/loopfinder_test.exe path/to/audio.flac --top=5

# 调整候选网格步长（默认 4；设为 0 仅使用 DP 节拍 + 频谱通量瞬态峰值）
build/Release/loopfinder_test.exe path/to/audio.flac --grid=0

# 开启 HPSS 谐波分离（默认关闭）
build/Release/loopfinder_test.exe path/to/audio.flac --hpss

# 关闭多声道亚帧无缝细化与爆音惩罚（默认开启）
build/Release/loopfinder_test.exe path/to/audio.flac --no-refine

# 关闭近同分下的时长优先策略（默认开启）
build/Release/loopfinder_test.exe path/to/audio.flac --no-duration-priority
```

### Android NDK (交叉编译)

```bash
cmake -B build \
    -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-24 \
    -DBUILD_FOR_ANDROID=ON
cmake --build build
```

输出：`build/libloopfinder.so`

## JNI 接口

```kotlin
package com.cpu.seamlessloopmobile.jni;

data class LoopPoint(
    val loopStart: Long,    // 采样点 (相对原始文件，已完成多声道无缝衔接细化)
    val loopEnd: Long,      // 采样点 (相对原始文件，已完成多声道无缝衔接细化)
    val noteDiff: Float,    // 音符距离
    val loudnessDiff: Float,// A 加权峰值响度差异 (dB)
    val score: Float        // 综合听感评分 [0, 1]
)

class NativeAudio {
    // 文件路径入口
    external fun analyzeLoopPoints(filePath: String, topN: Int): Array<LoopPoint>

    // 内存交错 float32 PCM 入口
    // 返回 [a0, b0, a1, b1, ...]，单位是采样帧号（相对 pcm 开头）
    external fun findLoopPoints(pcm: FloatArray, sampleRate: Int, channels: Int, topN: Int): LongArray
}
```

- 解码失败或参数非法时抛出 `RuntimeException` / `IllegalArgumentException`。
- 正常分析但未找到合适循环点时返回空数组 `emptyArray()` / `longArrayOf()`。

## 算法流水线

```
音频文件 (支持 Windows UTF-8 路径)
    ↓ dr_libs / stb_vorbis 解码
原始多声道 PCM (保留用于最终衔接细化) + 融合预处理 (单遍 downmix/峰值/块能量静音裁剪 + 归一化)
    ↓ 单遍流式融合 (PFFFT SSE/NEON + OpenMP, n_fft=2048, hop=512，零 2D 频谱矩阵分配，每线程 8KB L1 Cache 常驻)
    ├─→ 稀疏 Chroma filterbank (L∞ 归一化)
    ├─→ 真正的 A 加权响度特征 (1D 帧峰值 dB + 1D 能量前缀和)
    └─→ 8 kHz 对数频谱通量 → 自相关 BPM + Ellis DP 节拍跟踪 ∪ 瞬态峰值 ∪ 稀疏网格 (默认 step=4)
    ↓
候选对枚举 (动态 Chroma 距离阈值 0.0875 + A 加权响度差 <= 3.5 dB，无结果时自动放宽兜底)
    ↓
听感综合评分 (OpenMP 并行)
    ├─ 前后向几何加权 Chroma 余弦相似度 (边界窗口 >=25% 不误补 0)
    ├─ 200ms 边界响度跳变惩罚
    ├─ 双向连续性混合 (0.97 * max + 0.03 * min)
    └─ 1.0s 宏观跨边界响度断崖惩罚 (防高潮接安静前奏)
    ↓
原始多声道无缝衔接细化 (Top 候选)
    ├─ Stage 1: FFT 归一化互相关亚帧相位对齐 (±1 hop)
    ├─ Stage 2: 多声道联合最小二阶差分曲率 + 波形延续误差搜索 (±5ms)
    └─ Stage 3: 残余爆音检测与惩罚 (对比局部 64 样本自然曲率 P95)
    ↓
±50ms 样本级邻域去重 (O(N) 空间网格) → 近同分时长优先 (容差 1e-4) → Top N 返回
```

## 未实现 / 不承担

- 实时播放 (由 App/Oboe 处理)
- 音频导出 (split-audio/extend)
- 元数据标签写入
- 网络流下载
- 交互式 CLI
- M4A/AAC 解码 (dr_libs 不支持)
- FFmpeg 集成

## 许可证

本项目采用 [MIT License](LICENSE) 开源；内嵌第三方库许可证声明见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
