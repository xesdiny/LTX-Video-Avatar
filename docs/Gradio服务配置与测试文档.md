# Gradio 服务配置与测试文档

本文档详细说明如何配置和运行 LTX-Video-Avatar 的 Gradio Web 服务 (`app_demo.py`)，包括服务启动流程、配置说明和客户端测试方法。

## 1. Gradio 服务概述

### 1.1 服务架构

LTX-Video-Avatar Gradio 服务基于分布式架构设计：

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Rank 0 (主)   │    │   Rank 1 (从)   │    │   Rank 2 (从)   │
│  Web Interface  │    │  CFG Worker     │    │  CFG Worker     │
│  File I/O       │    │  Inference      │    │  Inference      │
│  Queue Mgmt     │    │                 │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                    ┌─────────────────┐
                    │  NCCL Backend   │
                    │  Synchronization│
                    └─────────────────┘
```

### 1.2 核心特性

- **分布式推理**: 支持多GPU并行加速
- **队列管理**: 异步请求处理和状态跟踪
- **多模态输入**: 支持图像、文本、音频条件
- **实时监控**: 日志记录和缓存管理
- **热重载**: 支持 LoRA 模型动态加载

## 2. 服务启动流程

### 2.1 启动命令

基于实际部署环境的启动方式：

```bash
# 单GPU启动 (调试模式)
torchrun --nproc_per_node=1 app_demo.py \
    --pipeline_config config/gradio_config.yaml \
    --output_dir outputs

# 4GPU并行启动 (生产模式 - 支持音频)
torchrun --nproc_per_node=4 app_demo.py \
    --pipeline_config config/gradio_config.yaml \
    --output_dir outputs

# 启动提示词增强服务 (需要单独GPU)
CUDA_VISIBLE_DEVICES="6" python -m vllm.entrypoints.openai.api_server \
    --model checkpoints/Qwen2.5-VL-7B-Instruct-AWQ \
    --dtype auto --api-key "token-abc456" \
    --port 8001 \
    --max-model-len 16384 \
    --served-model-name Qwen2.5-VL-7B-Instruct-AWQ \
    --disable-log-requests \
    --tensor-parallel-size 1 \
    --limit-mm-per-prompt image=1,video=1 \
    --gpu-memory-utilization 0.9
```

### 2.2 启动参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--pipeline_config` | str | `config/gradio_config.yaml` | 管道配置文件路径 |
| `--output_dir` | str | `outputs` | 输出目录 |
| `--log_dir` | str | `outputs/log` | 日志目录 |
| `--port` | int | `11238` | Web服务端口 |

### 2.3 初始化流程

```python
class LTXGenerator:
    def __init__(self, config_file: str, output_folder: str):
        # 1. 分布式环境初始化
        dist.init_process_group("nccl")
        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        
        # 2. 模型并行设置
        initialize_model_parallel(
            classifier_free_guidance_degree=dist.get_world_size()
        )
        
        # 3. 配置环境变量
        os.environ["OPENAI_UNDERSTAND_URL"] = config.prompt_enhancer_api_url
        os.environ["OPENAI_UNDERSTAND_API_KEY"] = config.prompt_enhancer_api_key
        
        # 4. 创建推理管道
        self.pipe = create_ltx_video_pipeline(...)
        
        # 5. 加载 LoRA 模型
        create_ltx_video_lora(self.pipe, ...)
        
        # 6. 并行化处理
        parallelize_ltx(self.pipe)
        
        # 7. 预热模型
        self.warmup()
```

## 3. 配置文件详解

### 3.1 实际Gradio配置文件 (config/gradio_config.yaml)

基于生产环境的实际配置：

```yaml
# 管道类型
pipeline_type: base

# 实际模型路径 (音频增强版本)
checkpoint_path: "checkpoints/LTX-Video/20250609_04-43-46_epoch1_ltxv-2b-0.9.6-dev-04-25-audio-normal-modulation-v4.safetensors"
lora_model_name_or_path_or_dict: "/mnt/nfs/prd-llm-15/data1/nidongwang/tmp/code/LTX-Video/checkpoints/LTX-Video/20250609_04-43-46_epoch1_20250618_09-41-22_epoch7_lora"
text_encoder_model_name_or_path: "checkpoints/PixArt-XL-2-1024-MS"

# 音频模型配置 (实际路径)
wav2vec_model_path: "checkpoints/wav2vec2-base-960h"
audio_proj_path: "checkpoints/LTX-Video/20250609_04-43-46_epoch1_audio_proj_2048"
vocal_separator_model: "checkpoints/audio-separator-models/model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"

# 推理参数
stg_scale: 1                     # 空间时序引导强度
rescaling_scale: 0.7             # 重缩放因子
skip_block_list: [19]            # 跳过第19层Transformer
num_inference_steps: 40          # 推理步数
stg_mode: "attention_values"     # STG模式

# VAE解码参数
decode_timestep: 0.025           # 解码时间步
decode_noise_scale: 0.0125       # 解码噪声尺度

# 性能优化
precision: "bfloat16"            # 半精度计算
offload_to_cpu: true            # CPU卸载
stochastic_sampling: false       # 禁用随机采样
sampler: "from_checkpoint"       # 从检查点加载采样器

# 提示词增强 (需要vLLM服务)
prompt_enhancement_words_threshold: 50    # 短于50词启用增强
prompt_enhancer_api: true                # 启用API增强
prompt_enhancer_image_caption_model_openapi_url: "http://localhost:8001/v1"
prompt_enhancer_image_caption_model_openapi_key: "token-abc456"

# 音频处理 (优化配置)
wav2vec_feature_mode: "last_hidden_status"  # 使用最后隐藏状态
window_range: (0, 1)                        # 音频窗口范围

# 模型类型
transformer_type: "diffusers"    # 使用diffusers格式
```

### 3.2 配置项详解

#### 3.2.1 模型路径
- `checkpoint_path`: 主模型权重文件
- `lora_model_name_or_path_or_dict`: LoRA适配器路径
- `audio_proj_path`: 音频投影模型路径
- `vocal_separator_model`: 人声分离模型路径

#### 3.2.2 推理参数
- `stg_scale`: 空间时序引导强度 (0.0-2.0)
- `num_inference_steps`: 推理步数 (20-50)
- `guidance_scale`: 文本引导强度 (3.0-5.0)
- `skip_block_list`: 跳过特定Transformer层以加速

#### 3.2.3 音频配置
- `wav2vec_feature_mode`: 
  - `"all_hidden_status"`: 使用所有隐藏状态
  - `"last_hidden_status"`: 仅使用最后隐藏状态
- `window_range`: 音频特征窗口范围

## 4. Web 界面功能

### 4.1 输入参数

| 参数 | 类型 | 范围 | 默认值 | 说明 |
|------|------|------|--------|------|
| `image_path` | file | - | - | 输入图像文件 |
| `prompt` | text | - | - | 文本提示词 |
| `negative_prompt` | text | - | - | 负面提示词 |
| `wav_path` | file | - | - | 音频文件 (可选) |
| `generate_num` | int | 1-4 | 1 | 生成视频数量 |
| `seed` | int | 0-999999 | 42 | 随机种子 |
| `num_frames` | int | 9-257 | 49 | 视频帧数 |
| `text_guidance_scale` | float | 1.0-10.0 | 4.5 | 文本引导强度 |
| `audio_guidance_scale_start` | float | 0.0-10.0 | 1.0 | 音频引导起始强度 |
| `audio_guidance_scale_end` | float | 0.0-10.0 | 5.0 | 音频引导结束强度 |
| `audio_start_percent` | float | 0.0-1.0 | 0.1 | 音频起始百分比 |
| `audio_end_percent` | float | 0.0-1.0 | 0.9 | 音频结束百分比 |
| `fps` | int | 15-30 | 25 | 输出帧率 |
| `target_width` | int | 256-1280 | 768 | 目标宽度 |
| `target_height` | int | 256-720 | 512 | 目标高度 |

### 4.2 界面组件

```python
def create_gradio_interface():
    with gr.Blocks(title="LTX-Video-Avatar Generator") as interface:
        # 输入区域
        with gr.Row():
            with gr.Column():
                image_input = gr.File(label="输入图像", file_types=["image"])
                prompt_input = gr.Textbox(label="提示词", lines=3)
                negative_prompt = gr.Textbox(label="负面提示词", lines=2)
                audio_input = gr.File(label="音频文件", file_types=["audio"])
            
            # 参数设置
            with gr.Column():
                seed_input = gr.Slider(0, 999999, value=42, label="随机种子")
                frames_input = gr.Slider(9, 257, value=49, step=8, label="帧数")
                guidance_input = gr.Slider(1.0, 10.0, value=4.5, label="文本引导强度")
                resolution_input = gr.Dropdown(
                    choices=["512x512", "768x512", "1024x576"],
                    value="768x512",
                    label="分辨率"
                )
        
        # 生成按钮
        generate_btn = gr.Button("生成视频", variant="primary")
        
        # 输出区域
        with gr.Row():
            video_output = gr.Video(label="生成的视频")
            log_output = gr.Textbox(label="日志", lines=10)
        
        # 绑定事件
        generate_btn.click(
            fn=process_inputs,
            inputs=[image_input, prompt_input, ...],
            outputs=[video_output, log_output]
        )
    
    return interface
```

## 5. 分布式处理流程

### 5.1 主进程 (Rank 0) 职责

```python
def process_inputs(...):
    if generator.local_rank == 0:
        # 1. 创建请求ID和标记文件
        request_id = int(time.time() * 1000)
        flag_file = f"{REQUESTS_FILE_PREFIX}{request_id}"
        
        # 2. 保存请求数据到JSON文件
        data = {...}
        with open(flag_file, "w") as f:
            json.dump(data, f)
        
        # 3. 执行推理
        output = generator.generate_video(**data)
        
        # 4. 清理标记文件
        os.remove(flag_file)
        
        # 5. 广播完成信号
        completion_tensor = torch.ones(1, device=device)
        dist.broadcast(completion_tensor, src=0)
        
        # 6. 同步等待
        dist.barrier()
        
        return output
```

### 5.2 从进程 (Rank 1-N) 职责

```python
def process_inputs(...):
    else:  # 从进程
        # 1. 监听请求文件
        request_files = [f for f in os.listdir(output_dir) 
                        if f.startswith(REQUESTS_FILE_PREFIX)]
        
        if request_files:
            # 2. 读取最新请求
            flag_file = sorted(request_files)[-1]
            with open(flag_file, "r") as f:
                data = json.load(f)
            
            # 3. 执行推理 (仅参与计算，不保存)
            generator.generate_video(**data)
            
            # 4. 等待主进程完成信号
            completion_tensor = torch.zeros(1, device=device)
            dist.broadcast(completion_tensor, src=0)
            
            # 5. 同步等待
            dist.barrier()
        
        return None
```

### 5.3 同步机制

1. **文件同步**: 通过共享文件系统传递请求数据
2. **张量广播**: 使用 `dist.broadcast` 传递完成信号
3. **屏障同步**: 使用 `dist.barrier` 确保所有进程同步

## 6. 队列管理和缓存

### 6.1 队列状态管理

```python
class QueueState:
    def __init__(self):
        self.current_requests = {}
        self.completed_requests = {}
        self.failed_requests = {}
        self.queue_lock = threading.Lock()
    
    def add_request(self, request_id, data):
        with self.queue_lock:
            self.current_requests[request_id] = {
                "data": data,
                "status": "pending",
                "timestamp": time.time()
            }
    
    def update_status(self, request_id, status):
        with self.queue_lock:
            if request_id in self.current_requests:
                self.current_requests[request_id]["status"] = status
```

### 6.2 缓存清理

```python
class CacheCleaner:
    def __init__(self, cache_dir, max_age_hours=24):
        self.cache_dir = cache_dir
        self.max_age_hours = max_age_hours
        self.running = True
    
    def start_cleaning(self):
        def clean_loop():
            while self.running:
                self.clean_old_files()
                time.sleep(3600)  # 每小时清理一次
        
        threading.Thread(target=clean_loop, daemon=True).start()
    
    def clean_old_files(self):
        cutoff_time = time.time() - (self.max_age_hours * 3600)
        for file_path in Path(self.cache_dir).glob("*"):
            if file_path.stat().st_mtime < cutoff_time:
                file_path.unlink()
```

## 7. 服务测试

### 7.1 完整启动测试流程

基于实际部署环境的完整测试步骤：

```bash
# 1. 环境准备
conda create -n ltx_video python=3.11
conda activate ltx_video
pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. 模型下载验证
ls -la checkpoints/LTX-Video/20250609_04-43-46_epoch1_ltxv-2b-0.9.6-dev-04-25-audio-normal-modulation-v4.safetensors
ls -la checkpoints/PixArt-XL-2-1024-MS/
ls -la checkpoints/wav2vec2-base-960h/
ls -la checkpoints/audio_proj/

# 3. 启动提示词增强服务
CUDA_VISIBLE_DEVICES="6" python -m vllm.entrypoints.openai.api_server \
    --model checkpoints/Qwen2.5-VL-7B-Instruct-AWQ \
    --dtype auto --api-key "token-abc456" \
    --port 8001 \
    --max-model-len 16384 \
    --served-model-name Qwen2.5-VL-7B-Instruct-AWQ \
    --disable-log-requests \
    --tensor-parallel-size 1 \
    --limit-mm-per-prompt image=1,video=1 \
    --gpu-memory-utilization 0.9 &

# 4. 启动Gradio服务 (4GPU模式)
torchrun --nproc_per_node=4 app_demo.py \
    --pipeline_config config/gradio_config.yaml \
    --output_dir outputs

# 5. 检查服务状态
curl http://localhost:11238/
python app_cli.py  # 客户端测试
```

### 7.2 功能测试

#### 7.2.1 实际测试用例

基于实际项目资源的测试：

1. **准备测试文件**:
   ```bash
   # 使用项目提供的测试资源
   EX_PROMPT=$(cat assets/examples/20250313-202115-1.txt)
   EX_IMG_PATH=assets/examples/20250313-202115-1.jpg
   EX_AUDIO_PATH=assets/examples/candy.wav
   
   # 验证文件存在
   ls -la assets/examples/
   ```

2. **Web界面测试**:
   - 访问 `http://localhost:11238`
   - 上传 `assets/examples/20250313-202115-1.jpg`
   - 输入提示词内容 (从20250313-202115-1.txt读取)
   - 上传音频文件 `assets/examples/candy.wav`
   - 设置参数:
     - 帧数: 97
     - 分辨率: 960×544
     - 文本引导强度: 4.5
     - 音频引导: 1.0-5.0

3. **预期结果**:
   - 生成97帧音频同步视频
   - 输出文件: `outputs/video_output_0_*.mp4`
   - 带音频版本: `outputs/video_output_0_*_has_audio.mp4`
   - 推理时间: ~20-30秒 (4GPU模式)

#### 7.2.2 音频条件测试

1. **音频文件准备**:
   ```bash
   # 使用16kHz单声道WAV文件
   ffmpeg -i input.mp3 -ar 16000 -ac 1 test_audio.wav
   ```

2. **测试流程**:
   - 上传图像和音频文件
   - 设置音频引导参数
   - 生成带音频同步的视频

#### 7.2.3 并发测试

```python
import requests
import concurrent.futures
import time

def test_concurrent_requests():
    base_url = "http://localhost:11238"
    
    def send_request(i):
        files = {"image": open("test.jpg", "rb")}
        data = {
            "prompt": f"Test prompt {i}",
            "seed": i * 42,
            "num_frames": 25
        }
        response = requests.post(f"{base_url}/generate", files=files, data=data)
        return response.status_code, response.json()
    
    # 并发发送10个请求
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(send_request, i) for i in range(10)]
        results = [future.result() for future in futures]
    
    return results
```

### 7.3 性能监控

#### 7.3.1 GPU使用监控

```bash
# 实时GPU监控
watch -n 1 nvidia-smi

# 内存使用统计
python -c "
import torch
print(f'GPU Memory: {torch.cuda.memory_allocated()/1024**3:.2f}GB')
print(f'GPU Cached: {torch.cuda.memory_reserved()/1024**3:.2f}GB')
"
```

#### 7.3.2 日志分析

```bash
# 查看推理时间统计
grep "inference_time" outputs/log/*.log | awk '{print $NF}' | sort -n

# 查看错误日志
grep "ERROR" outputs/log/*.log

# 监控队列状态
tail -f outputs/log/gradio_server.log | grep "Queue"
```

## 8. 故障排除

### 8.1 常见问题

#### 8.1.1 分布式启动失败

**错误**: `RuntimeError: Address already in use`

**解决方案**:
```bash
# 检查端口占用
netstat -tlnp | grep :11238

# 杀死相关进程
pkill -f app_demo.py

# 设置不同端口
export MASTER_PORT=12346
```

#### 8.1.2 模型加载失败

**错误**: `FileNotFoundError: checkpoint not found`

**解决方案**:
```bash
# 检查模型文件路径
ls -la checkpoints/LTX-Video/

# 更新配置文件中的路径
vim config/gradio_config.yaml
```

#### 8.1.3 内存不足

**错误**: `CUDA out of memory`

**解决方案**:
```yaml
# 在配置文件中启用优化
offload_to_cpu: true
precision: "bfloat16"
skip_block_list: [19, 20, 21]  # 跳过更多层
```

### 8.2 调试技巧

1. **单GPU调试**:
   ```bash
   python app_demo.py --pipeline_config config/gradio_config.yaml
   ```

2. **详细日志**:
   ```bash
   export NCCL_DEBUG=INFO
   export CUDA_LAUNCH_BLOCKING=1
   ```

3. **内存分析**:
   ```python
   import torch
   torch.cuda.memory._record_memory_history(True)
   # 运行推理
   torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
   ```

## 9. 生产部署建议

### 9.1 实际硬件配置

基于生产环境验证的配置建议：

- **推荐配置**: 4×RTX 3090 (24GB) 或更高
- **最小配置**: 1×RTX 3090 (24GB VRAM) 
- **CPU**: 16核以上，充足内存 (32GB+)
- **存储**: NVMe SSD 50GB+ (模型30GB + 输出20GB)
- **网络**: 千兆以上，支持NCCL通信
- **CUDA**: 11.7+ (推荐12.4)

### 9.2 实际部署优化

基于生产环境的优化建议：

1. **模型管理**:
   ```bash
   # 使用软链接管理模型版本
   ln -sf 20250609_04-43-46_epoch1_*.safetensors current_model.safetensors
   
   # 预热缓存
   mkdir -p outputs/gradio_cache
   ```

2. **性能监控**:
   ```bash
   # GPU使用率监控
   watch -n 1 nvidia-smi
   
   # 推理时间统计
   grep "inference_time" outputs/log/*.log | awk '{print $NF}' | sort -n
   
   # 队列状态监控  
   tail -f outputs/log/gradio_server.log | grep "Queue\|Request"
   ```

3. **缓存清理**:
   ```bash
   # 自动清理3天前的缓存 (在app_demo.py中实现)
   find outputs/gradio_cache -mtime +3 -delete
   
   # 定期清理输出文件
   find outputs -name "*.mp4" -mtime +7 -delete
   ```

4. **环境变量优化**:
   ```bash
   # NCCL优化
   export NCCL_P2P_DISABLE=1
   export NCCL_IB_DISABLE=1
   export NCCL_DEBUG=INFO
   
   # CUDA优化
   export CUDA_LAUNCH_BLOCKING=0
   export CUDA_CACHE_PATH=/tmp/cuda_cache
   ```

### 9.3 安全考虑

1. **访问控制**: 添加身份验证和授权
2. **输入验证**: 限制文件大小和格式
3. **资源限制**: 设置推理超时和队列长度
4. **日志审计**: 记录所有请求和操作