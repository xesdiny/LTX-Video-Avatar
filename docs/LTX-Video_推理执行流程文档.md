# LTX-Video-Avatar 推理执行流程文档

本文档详细分析 LTX-Video-Avatar 模型的推理执行流程，包括单机推理 (`inference.py`) 和并行推理 (`inference_parallel.py`) 的完整操作逻辑。

## 1. 单机推理流程 (inference.py)

### 1.1 核心组件和依赖

```python
# 关键导入
from ltx_video.models.autoencoders.causal_video_autoencoder import CausalVideoAutoencoder
from ltx_video.models.transformers.transformer3d import Transformer3DModel
from ltx_video.pipelines.pipeline_ltx_video import LTXVideoPipeline, LTXMultiScalePipeline
from ltx_video.schedulers.rf import RectifiedFlowScheduler
from ltx_video.utils.audio_utils import MemoProcessAudio
```

### 1.2 推理执行步骤

#### 步骤1: 参数解析和配置加载
```bash
python inference.py --prompt "PROMPT" --pipeline_config configs/ltxv-13b-0.9.7-distilled.yaml
```

- 解析命令行参数 (`get_args()`)
- 加载 YAML 配置文件
- 设置设备和精度配置
- 初始化随机种子

#### 步骤2: 模型和管道创建
```python
def create_ltx_video_pipeline():
    # 1. 加载文本编码器 (T5)
    text_encoder = T5EncoderModel.from_pretrained(text_encoder_path)
    tokenizer = T5Tokenizer.from_pretrained(text_encoder_path)
    
    # 2. 加载 Transformer 模型
    transformer = Transformer3DModel.from_pretrained(checkpoint_path)
    
    # 3. 加载 VAE 自编码器
    vae = CausalVideoAutoencoder.from_pretrained(vae_path)
    
    # 4. 加载音频处理模块 (可选)
    if audio_proj_path:
        audio_processor = MemoProcessAudio.from_pretrained(wav2vec_path)
    
    # 5. 创建调度器
    scheduler = RectifiedFlowScheduler.from_config(scheduler_config)
    
    # 6. 组装管道
    pipeline = LTXVideoPipeline(
        transformer=transformer,
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        audio_processor=audio_processor
    )
```

#### 步骤3: 输入预处理
```python
# 1. 维度填充到32的倍数
height_padded = ((height - 1) // 32 + 1) * 32
width_padded = ((width - 1) // 32 + 1) * 32
num_frames_padded = ((num_frames - 2) // 8 + 1) * 8 + 1

# 2. 图像/视频条件处理
if conditioning_media_paths:
    conditioning_items = prepare_conditioning(
        conditioning_media_paths=conditioning_media_paths,
        conditioning_start_frames=conditioning_start_frames,
        height=height, width=width, num_frames=num_frames
    )

# 3. 音频条件处理 (可选)
if wav_path:
    audio_features = process_audio(wav_path)
```

#### 步骤4: 提示词增强 (可选)
```python
if enhance_prompt and len(prompt.split()) < threshold:
    enhanced_prompt = generate_cinematic_prompt(prompt)
```

#### 步骤5: 推理执行
```python
# 设置生成器和引导参数
generator = torch.Generator(device=device).manual_seed(seed)

# 执行推理
images = pipeline(
    prompt=prompt,
    negative_prompt=negative_prompt,
    height=height_padded,
    width=width_padded,
    num_frames=num_frames_padded,
    num_inference_steps=num_inference_steps,
    guidance_scale=guidance_scale,
    generator=generator,
    conditioning_items=conditioning_items,
    audio_features=audio_features,
    stg_scale=stg_scale,
    stg_mode=stg_mode,
    output_type="pt"
).images
```

#### 步骤6: 后处理和保存
```python
# 1. 裁剪填充区域
images = images[:, :, :num_frames, pad_top:pad_bottom, pad_left:pad_right]

# 2. 转换为视频格式
video_np = images.permute(1, 2, 3, 0).cpu().float().numpy()
video_np = (video_np * 255).astype(np.uint8)

# 3. 保存视频文件
with imageio.get_writer(output_path, fps=fps) as video:
    for frame in video_np:
        video.append_data(frame)

# 4. 合并音频 (可选)
if wav_path:
    os.system(f"ffmpeg -i '{video_path}' -i '{wav_path}' '{output_with_audio}'")
```

### 1.3 支持的生成模式

#### 1.3.1 图像到视频 (Image-to-Video) - 基础音频条件模式

基于 `deploy_readme.md` 的实际资源配置：

```bash
# 准备示例资源
EX_PROMPT=$(cat assets/examples/20250313-202115-1.txt)
EX_IMG_PATH=assets/examples/20250313-202115-1.jpg
EX_AUDIO_PATH=assets/examples/candy.wav

# 单卡推理 (带音频条件)
NCCL_P2P_DISABLE="1" NCCL_IB_DISABLE="1" python inference.py \
    --pipeline_config configs/ltxv-2b-0.9.6-dev-audio.yaml \
    --offload_to_cpu \
    --prompt_enhancer_api \
    --conditioning_media_paths $EX_IMG_PATH \
    --conditioning_start_frames 0 \
    --prompt "$EX_PROMPT" \
    --wav_path $EX_AUDIO_PATH \
    --num_frames 97 \
    --width 960 \
    --height 544
```

#### 1.3.2 文本到视频 (Text-to-Video)

```bash
# 无音频条件的文本生成
python inference.py \
    --pipeline_config configs/ltxv-2b-0.9.6-dev-audio.yaml \
    --prompt "A beautiful girl walking in a garden with flowers blooming" \
    --num_frames 49 \
    --width 768 \
    --height 512 \
    --offload_to_cpu
```

#### 1.3.3 高分辨率生成

```bash
# 高分辨率模式 (需要更多显存)
python inference.py \
    --pipeline_config configs/ltxv-2b-0.9.6-dev-audio.yaml \
    --conditioning_media_paths $EX_IMG_PATH \
    --conditioning_start_frames 0 \
    --prompt "$EX_PROMPT" \
    --num_frames 153 \
    --width 1280 \
    --height 720 \
    --num_inference_steps 50
```

## 2. 并行推理流程 (inference_parallel.py)

### 2.1 分布式架构

并行推理使用 xFuser 框架实现 Classifier-Free Guidance (CFG) 并行化：

```python
# 初始化分布式环境
dist.init_process_group("nccl")
init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())

# 设置并行度
classifier_free_guidance_degree = 3  # 或 4 (支持音频时)
initialize_model_parallel(
    sequence_parallel_degree=1,
    ulysses_degree=1,
    classifier_free_guidance_degree=classifier_free_guidance_degree,
)
```

### 2.2 并行化实现

#### Transformer 并行化
```python
def parallelize_ltx(factory: LTXVideoPipeline):
    """为 LTX Transformer 添加 CFG 并行能力"""
    
    transformer = factory.transformer
    original_forward = transformer.forward
    
    def new_forward(self, hidden_states, ...):
        # 1. 输入分片
        hidden_states = torch.chunk(
            hidden_states, 
            get_classifier_free_guidance_world_size(), 
            dim=0
        )[get_classifier_free_guidance_rank()]
        
        # 2. 执行原始 forward
        output = original_forward(hidden_states=hidden_states, ...)
        
        # 3. 收集并合并结果
        sample = output[0].contiguous()
        sample = get_cfg_group().all_gather(sample, dim=0)
        
        return output.__class__(sample, *output[1:])
```

### 2.3 并行推理执行流程

#### 步骤1: 多进程启动

基于实际部署配置的并行推理命令：

**无音频模块 (3卡并行)**
```bash
torchrun --nproc_per_node=3 --master-port=29501 inference_parallel.py \
    --pipeline_config configs/ltxv-2b-0.9.6-dev-audio.yaml \
    --offload_to_cpu \
    --prompt_enhancer_api \
    --conditioning_media_paths $EX_IMG_PATH \
    --conditioning_start_frames 0 \
    --prompt "$EX_PROMPT" \
    --num_frames 97 \
    --width 960 \
    --height 544
```

**包含音频模块 (4卡并行)**
```bash
torchrun --nproc_per_node=4 --master-port=29501 inference_parallel.py \
    --pipeline_config configs/ltxv-2b-0.9.6-dev-audio.yaml \
    --offload_to_cpu \
    --prompt_enhancer_api \
    --conditioning_media_paths $EX_IMG_PATH \
    --conditioning_start_frames 0 \
    --prompt "$EX_PROMPT" \
    --wav_path $EX_AUDIO_PATH \
    --num_frames 97 \
    --width 960 \
    --height 544
```

#### 步骤2: 进程角色分配
- **无音频模式**: 3卡并行 (CFG需要3个并行度)
- **音频模式**: 4卡并行 (CFG+音频条件需要4个并行度)
- **Rank 0**: 主进程，负责输出保存和协调
- **Rank 1-N**: 从进程，参与 CFG 计算
- **所有进程**: 共同执行 Transformer 前向传播

#### 步骤3: 同步执行
```python
def infer(factory: LTXVideoPipeline, args: argparse.Namespace, rank: int):
    # 主进程创建输出目录
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 所有进程执行推理
    images = factory(
        skip_layer_strategy=skip_layer_strategy,
        generator=generator,
        **sample_kwargs
    ).images
    
    # 只有主进程保存结果
    if rank == 0:
        save_output(images, output_dir)
        return output_filename_list
    else:
        return None
```

### 2.4 性能优化特性

1. **CFG 并行**: 将 Classifier-Free Guidance 的正负提示词并行计算
2. **STG 支持**: 空间时序引导 (Spatiotemporal Guidance) 并行化
3. **内存优化**: 分片处理减少单卡内存占用
4. **通信优化**: 使用 all_gather 高效合并结果

## 3. 模型组件详解

### 3.1 VAE 编码器 (CausalVideoAutoencoder)
- **功能**: 将视频压缩到潜在空间
- **输入**: RGB 视频 (B, C, T, H, W)
- **输出**: 潜在表示 (B, C_latent, T//8, H//8, W//8)
- **因果性**: 保证时序一致性

### 3.2 3D Transformer (Transformer3DModel)
- **架构**: 基于 DiT 的 3D 注意力机制
- **输入**: 潜在表示 + 文本嵌入 + 音频特征
- **输出**: 去噪后的潜在表示
- **特性**: 支持条件输入和跳层策略

### 3.3 文本编码器 (T5EncoderModel)
- **模型**: T5-XXL (PixArt-alpha variant)
- **输入**: 文本提示词
- **输出**: 文本特征嵌入
- **长度**: 最大 300 tokens

### 3.4 音频处理器 (MemoProcessAudio)
- **输入**: 音频文件 (.wav, .mp3, etc.)
- **预处理**: Wav2Vec2 特征提取
- **输出**: 音频特征嵌入
- **同步**: 与视频帧对齐

## 4. 配置文件详解

### 4.1 管道类型

1. **基础管道** (`pipeline_type: base`)
   ```yaml
   pipeline_type: base
   checkpoint_path: "ltxv-2b-0.9.6-dev.safetensors"
   ```

2. **多尺度管道** (`pipeline_type: multi-scale`)
   ```yaml
   pipeline_type: multi-scale
   checkpoint_path: "ltxv-13b-0.9.7-distilled.safetensors"
   spatial_upscaler_model_path: "ltxv-spatial-upscaler-0.9.7.safetensors"
   downscale_factor: 0.6666666
   ```

### 4.2 实际部署配置参数

基于生产环境的具体配置：

```yaml
# 实际模型路径 (音频增强版本)
checkpoint_path: "checkpoints/LTX-Video/20250609_04-43-46_epoch1_ltxv-2b-0.9.6-dev-04-25-audio-normal-modulation-v4.safetensors"
text_encoder_model_name_or_path: "checkpoints/PixArt-XL-2-1024-MS"

# 音频模型配置
wav2vec_model_path: "checkpoints/wav2vec2-base-960h"
audio_proj_path: "checkpoints/audio_proj"  # 20250609_04-43-46_epoch1_audio_proj_2048
vocal_separator_model: "checkpoints/audio-separator-models/model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"

# 推理参数
guidance_scale: 3.0               # 文本引导强度
stg_scale: 1.0                   # 空间时序引导强度 (启用STG)
rescaling_scale: 0.7             # 重缩放因子
num_inference_steps: 40          # 推理步数
stg_mode: "attention_values"     # STG模式

# VAE解码参数
decode_timestep: 0.025           # 解码时间步
decode_noise_scale: 0.0125       # 解码噪声尺度

# 音频处理配置
wav2vec_feature_mode: "last_hidden_status"  # 使用最后隐藏状态
window_range: (0, 1)             # 音频窗口范围

# 性能优化
precision: "bfloat16"            # 半精度计算
offload_to_cpu: true             # CPU卸载
skip_block_list: [19]            # 跳过第19层Transformer块
sampler: "from_checkpoint"       # 从检查点加载采样器

# 提示词增强
prompt_enhancement_words_threshold: 50  # 短于50词启用增强
prompt_enhancer_api: true               # 启用API增强
stochastic_sampling: false              # 禁用随机采样
transformer_type: "diffusers"           # 使用diffusers格式
```

### 4.3 时间步配置 (多尺度)

```yaml
first_pass:
  timesteps: [1.0000, 0.9937, 0.9875, 0.9812, 0.9750, 0.9094, 0.7250]
  guidance_scale: 1
  stg_scale: 0

second_pass:
  timesteps: [0.9094, 0.7250, 0.4219]
  guidance_scale: 1
  stg_scale: 0
```

## 5. 性能优化策略

### 5.1 内存优化

1. **CPU 卸载**
   ```python
   offload_to_cpu=True  # 将未使用的模型移到CPU
   ```

2. **跳层策略**
   ```python
   skip_block_list=[42]  # 跳过特定 Transformer 层
   ```

3. **混合精度**
   ```python
   precision="bfloat16"  # 使用 bfloat16 精度
   ```

### 5.2 速度优化

1. **蒸馏模型**
   - 15倍加速
   - 不需要 CFG 和 STG
   - 支持更少的推理步数

2. **并行推理**
   - CFG 并行化
   - 2-3倍加速
   - 支持多GPU

3. **量化模型**
   - FP8 量化
   - 减少 VRAM 占用
   - 保持质量

## 6. 约束和限制

### 6.1 实际硬件要求

基于生产环境测试结果：

- **最低配置**: RTX 3090 (24GB VRAM)
- **推荐配置**: 3×RTX 3090 或更高 (sm89+)
- **音频模式**: 4张GPU (CFG+音频条件并行)
- **磁盘空间**: 至少20GB (模型30GB + 输出10GB)
- **CUDA版本**: 11.7+ (推荐12.4)

### 6.2 实际性能指标

**单卡模式 (RTX 3090)**
- 分辨率 768×512, 49帧: ~30秒推理时间
- RTF (Real-Time Factor): ~15.84
- 显存占用峰值: ~12GB

**分布式模式 (3×RTX 3090)**
- 分辨率 768×512, 49帧: ~17秒推理时间  
- RTF: ~8.6
- 单卡显存占用: ~12GB

**最大支持规格**
- 最大分辨率: 1280×720
- 最大帧数: 153帧
- 最大批次: 4

### 6.3 实际输入约束
- **分辨率**: 必须被32整除
  - 标准: 768×512, 960×544
  - 高分辨率: 1280×720 (需要更多显存)
- **帧数**: 8n+1 格式 (9, 17, 25, 49, 97, 153)
- **音频**: 16kHz采样率，单声道WAV推荐
- **提示词**: 支持中英文，短于50词自动增强

## 7. 故障排除

### 7.1 常见错误

1. **CUDA内存不足**
   ```bash
   # 解决方案
   --offload_to_cpu true
   --precision bfloat16
   ```

2. **维度不匹配**
   ```bash
   # 检查输入约束
   height % 32 == 0
   width % 32 == 0
   num_frames % 8 == 1
   ```

3. **分布式失败**
   ```bash
   # 环境变量设置
   export MASTER_ADDR=localhost
   export MASTER_PORT=12345
   export NCCL_DEBUG=INFO
   ```

### 7.2 性能调优建议

1. **快速预览**: 使用蒸馏模型 + 低分辨率
2. **高质量**: 使用完整模型 + 多尺度管道
3. **实时应用**: 使用量化模型 + 并行推理
4. **内存受限**: 启用CPU卸载 + 跳层策略