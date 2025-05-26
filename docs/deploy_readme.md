# LTX-Video 部署文档

本文档介绍如何部署和使用 LTX-Video 服务，包括离线推理和在线服务两种模式。

## 1. 环境要求

- Python 3.8+
- CUDA 11.7+
- 显存要求：至少 24GB (推荐使用 sm89 或更高配置)
- 磁盘空间：至少 20GB (各个模型文件约30GB，生成视频和缓存约10GB)

## 2. 环境安装

```bash
# 1. 创建并激活conda环境
conda create -n ltx_video python=3.11
conda activate ltx_video

# 2. 安装PyTorch
pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# 3. 安装依赖包
pip install -r requirements.txt
```

requirements.txt 内容如下：
```txt
accelerate==1.3.0
av==14.2.0
diffusers==0.32.0
einops==0.8.0
ffmpeg-python==0.2.0
gradio==5.9.1
gradio_client==1.5.2
httpx==0.27.2
imageio==2.36.0
imageio-ffmpeg==0.5.1
numpy==1.26.4
omegaconf==2.3.0
openai==1.55.0
pillow>=10.4.0
safetensors==0.4.5
sentencepiece==0.2.0
transformers==4.48.3
vllm==0.6.4.post1
yunchang==0.6.0
xformers==0.0.28.post3
xfuser==0.4.0
```

## 3. 模型准备

1. 下载预训练模型：
```bash
mkdir -p checkpoints
cd checkpoints

# 下载工具
wget https://hf-mirror.com/hfd/hfd.sh
chmod a+x hfd.sh
export HF_ENDPOINT=https://hf-mirror.com

# 下载模型文件
./hfd.sh Lightricks/LTX-Video
./hfd.sh PixArt-alpha/PixArt-XL-2-1024-MS
./hfd.sh facebook/wav2vec2-base-960h


# 攜帶Audio嵌入版本
## DiT 權重 (3选1下载)
cd LTX-Video
=========================
wget http://mobvoi-oss/v1/tencent/tc-nj-speech-pri-1324023246/avatar/ltx_video/weight/20250507_15-09-54_epoch12_ltxv-2b-0.9.6-dev-04-25-audio-normal-modulation-v2.safetensors
=========================
wget http://mobvoi-oss/v1/ufile/mobvoi-speech-private/avatar/ltx_video/weight/20250507_15-09-54_epoch12_ltxv-2b-0.9.6-dev-04-25-audio-normal-modulation-v2.safetensors
=========================
wget https://tc-nj-speech-pri-cdn.mobvoi.com/avatar/ltx_video/weight/20250507_15-09-54_epoch12_ltxv-2b-0.9.6-dev-04-25-audio-normal-modulation-v2.safetensors

cd ..

## 特征適配器 (3选1下载)
mkdir audio_proj
cd audio_proj
=========================
wget http://mobvoi-oss/v1/ufile/mobvoi-speech-private/avatar/ltx_video/weight/memo/audio_proj/config.json
wget http://mobvoi-oss/v1/ufile/mobvoi-speech-private/avatar/ltx_video/weight/memo/audio_proj/diffusion_pytorch_model.safetensors
=========================
wget http://mobvoi-oss/v1/tencent/tc-nj-speech-pri-1324023246/avatar/ltx_video/weight/memo/audio_proj/config.json
wget http://mobvoi-oss/v1/tencent/tc-nj-speech-pri-1324023246/avatar/ltx_video/weight/memo/audio_proj/diffusion_pytorch_model.safetensors
=========================
wget https://tc-nj-speech-pri-cdn.mobvoi.com//avatar/ltx_video/weight/memo/audio_proj/config.json
wget https://tc-nj-speech-pri-cdn.mobvoi.com//avatar/ltx_video/weight/memo/audio_proj/diffusion_pytorch_model.safetensors
cd ..

# 增强prompt 需要下载模型文件
./hfd.sh Qwen/Qwen2.5-VL-7B-Instruct-AWQ
```

2. 准备示例资源：
```bash
mkdir -p assets/examples
# 放置测试图片,提示词文件,16K音頻切片
```

## 4. 配置文件

创建配置文件 `config/gradio_config.yaml`：

```yaml
pipeline_type: base

checkpoint_path: "checkpoints/LTX-Video/20250507_15-09-54_epoch12_ltxv-2b-0.9.6-dev-04-25-audio-normal-modulation-v2.safetensors"
stg_scale: 1
rescaling_scale: 0.7
skip_block_list: [19]
num_inference_steps: 40
stg_mode: "attention_values"
decode_timestep: 0.025
decode_noise_scale: 0.0125
text_encoder_model_name_or_path: "checkpoints/PixArt-XL-2-1024-MS"
precision: "bfloat16"
sampler: "from_checkpoint" # options: "uniform", "linear-quadratic", "from_checkpoint"
prompt_enhancement_words_threshold: 50
stochastic_sampling: false
wav2vec_model_path: "checkpoints/wav2vec2-base-960h"
audio_proj_path: "checkpoints/audio_proj"


offload_to_cpu: True
prompt_enhancer_api: True
prompt_enhancer_image_caption_model_openapi_url: "http://localhost:8001/v1"
prompt_enhancer_image_caption_model_openapi_key: "token-abc456"
transformer_type: "diffusers"
```

创建配置文件 `config/ltxv-2b-0.9.6-dev-audio.yaml`：
```yaml
pipeline_type: base
checkpoint_path: "checkpoints/LTX-Video/20250507_15-09-54_epoch12_ltxv-2b-0.9.6-dev-04-25-audio-normal-modulation-v2.safetensors"
guidance_scale: 3
stg_scale: 1
rescaling_scale: 0.7
skip_block_list: [19]
num_inference_steps: 40
stg_mode: "attention_values"
decode_timestep: 0.025
decode_noise_scale: 0.0125
text_encoder_model_name_or_path: "checkpoints/PixArt-XL-2-1024-MS"
precision: "bfloat16"
sampler: "from_checkpoint"
prompt_enhancement_words_threshold: 50
stochastic_sampling: false
wav2vec_model_path: "checkpoints/wav2vec2-base-960h"
audio_proj_path: "checkpoints/audio_proj"

```

## 5. 使用方式

### 5.1 离线推理

#### 单卡推理
```bash
EX_PROMPT=`cat assets/examples/20250313-202115-1.txt`
EX_IMG_PATH=assets/examples/20250313-202115-1.jpg
EX_AUDIO_PATH=assets/examples/candy.wav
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

#### 分布式推理
##### 無音頻（3卡并行）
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

##### 包含音頻模塊（4卡并行）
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

### 5.2 在线服务

#### 增强prompt 服务
```bash
# 理解模型 &增强模型
CUDA_VISIBLE_DEVICES="6" python  -m vllm.entrypoints.openai.api_server \
--model checkpoints/Qwen2.5-VL-7B-Instruct-AWQ \
--dtype auto --api-key "token-abc456" \
--port 8001 \
--max-model-len 16384  \
--served-model-name Qwen2.5-VL-7B-Instruct-AWQ \
--disable-log-requests \
--tensor-parallel-size 1 \
--limit-mm-per-prompt image=1,video=1 \
--gpu-memory-utilization 0.9

```
#### 启动服务
```bash
# 启动单卡分布式Gradio服务
torchrun --nproc_per_node=1 app_demo.py \
    --pipeline_config config/gradio_config.yaml \
    --output_dir outputs 
    

# 启动4卡分布式Gradio服务
torchrun --nproc_per_node=4 app_demo.py \
    --pipeline_config config/gradio_config.yaml \
    --output_dir outputs 
```

#### 客户端调用
```bash
python app_cli.py
```
也可以直接访问Web界面：`http://localhost:11238`

## 6. 参数说明

### 6.1 核心参数
- `--ckpt_path`: 模型路径
- `--input_image_path`: 输入图片路径
- `--prompt`: 生成提示词
- `--output_path`: 输出目录
- `--num_frames`: 视频帧数 (默认49)
- `--frame_rate`: 帧率 (默认25)
- `--width`: 视频宽度 (建议768-1280)
- `--height`: 视频高度 (建议512-720)

### 6.2 高级参数
- `--seed`: 随机种子 (默认42)
- `--num_inference_steps`: 推理步数 (默认40)
- `--guidance_scale`: 引导尺度 (默认3.0)
- `--precision`: 计算精度 ("bfloat16"/"mixed_precision")
- `--stg_scale`: 时空引导尺度 (默认1.0)
- `--stg_mode`: 时空引导模式 (默认"attention_values")

## 7. 性能指标

### 7.1 单卡模式 (RTX 3090)
- 分辨率 768x512, 49帧:
  - 推理时间: ~30秒
  - RTF (Real-Time Factor): ~15.84
  - 显存占用峰值: ~12GB

### 7.2 分布式模式 (3x 3090)
- 分辨率 768x512, 49帧:
  - 推理时间: ~17秒
  - RTF: ~8.6
  - 单卡显存占用峰值: ~12GB

### 7.3 最大支持规格
- 最大分辨率: 1280x720
- 最大帧数: 153帧
- 最大批次: 4

## 8. 测试结果

成功运行后，您将在outputs目录下看到生成的视频文件：
```
outputs/
├── video_output_0_beautiful_girl_garden_42_768x512x49_0.mp4
└── video_output_1_beautiful_girl_garden_43_768x512x49_0.mp4
```

### Web界面功能
1. 图片上传与预览
2. 提示词输入与翻译
3. 参数调节面板
4. 实时状态显示
5. 多视频结果展示
6. 日志查看功能

## 9. 常见问题

1. 显存不足
   - 尝试减小视频分辨率 (建议 768x512)
   - 启用 `offload_to_cpu` 选项
   - 减少 `num_frames` (建议49帧)
   - 使用更小的batch size (generate_num=1)

2. 服务启动失败
   - 检查端口是否被占用 (默认11238)
   - 确认CUDA版本兼容性 (需要11.7+)
   - 检查模型文件是否完整 (约10GB)
   - 确保有3张可用的GPU (分布式模式)

3. 生成速度优化
   - 使用分布式推理模式 (推荐)
   - 适当减少 num_inference_steps (默认40)
   - 根据实际需求调整视频参数
   - 使用较新的GPU (推荐A5000及以上)

4. 生成质量优化
   - 调整 guidance_scale (默认3.0)
   - 优化提示词描述
   - 使用高质量的输入图片
   - 适当增加推理步数

## 10. 注意事项

1. 分布式模式需要3张显卡，用于CFG并行计算
2. 建议使用相对较新的GPU以获得更好的性能
3. 请确保有足够的磁盘空间存储生成的视频
4. 在线服务模式下会自动清理3天前的缓存文件
5. 支持中英文提示词，支持自动翻译
6. 可以通过Web界面查看实时日志
7. 定期检查并清理outputs目录下的临时文件 
