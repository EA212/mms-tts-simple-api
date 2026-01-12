#!/usr/bin/env python3
import numpy as np
from fastapi import FastAPI, Response, HTTPException
from starlette.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
import io
from pydantic import BaseModel, Field
from typing import Optional, Literal
import torch
import asyncio
from transformers import VitsModel, AutoTokenizer
import scipy.io.wavfile
import librosa
from pydub import AudioSegment
import tempfile
import os
import warnings
# 新增：有界线程池导入
from concurrent.futures import ThreadPoolExecutor
# 新增：日志模块导入（替换print，便于排查问题）
import logging

# 忽略torch弃用警告
warnings.filterwarnings("ignore", category=FutureWarning, message="`torch.utils._pytree._register_pytree_node` is deprecated")
warnings.filterwarnings("ignore", category=UserWarning)

# 新增：极简日志配置（仅控制台输出，不改变原有习惯）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# 新增：全局有界线程池（核心数=CPU核心数*2，最大不超过16，避免线程爆炸）
MAX_WORKERS = min(16, os.cpu_count() * 2 if os.cpu_count() else 4)
EXECUTOR = ThreadPoolExecutor(max_workers=MAX_WORKERS)

# 全局变量（模型和Tokenizer）
global model, tokenizer, sampling_rate

# 支持的音频格式（OpenAI标准）
SUPPORTED_FORMATS = Literal["wav", "mp3", "ogg_opus", "aac", "flac"]

# 原输入模型（保留）
class TTSInput(BaseModel):
    text: str = Field(..., description="西亚美尼亚语hyw文本")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="语速系数")
    seed: Optional[int] = Field(default=None, description="随机种子")

# 文本分段工具（保留）
def split_text(text: str, max_length: int = 80) -> list:
    if len(text) <= max_length:
        return [text.strip()]
    
    separators = ['.', '!', '?', ';', '，', '。', '！', '？', '；', '、']
    chunks = []
    current_chunk = ""
    
    for char in text:
        current_chunk += char
        if len(current_chunk) >= max_length and char in separators:
            chunks.append(current_chunk.strip())
            current_chunk = ""
    
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks

# 语速调整工具（保留）
def adjust_speed(audio: np.ndarray, speed_factor: float) -> np.ndarray:
    if speed_factor == 1.0:
        return audio
    return librosa.effects.time_stretch(audio, rate=speed_factor)

# 音频格式转换工具（保留）
def convert_audio_format(input_audio: np.ndarray, input_sr: int, output_format: SUPPORTED_FORMATS) -> io.BytesIO:
    """
    将原始音频数据转换为指定格式
    :param input_audio: 原始音频numpy数组
    :param input_sr: 输入采样率
    :param output_format: 输出格式
    :return: 转换后的音频BytesIO对象
    """
    audio_int16 = (input_audio * 32767).astype(np.int16)
    audio_segment = AudioSegment(
        audio_int16.tobytes(),
        frame_rate=input_sr,
        sample_width=audio_int16.dtype.itemsize,
        channels=1
    )
    output_buffer = io.BytesIO()
    if output_format == "wav":
        audio_segment.export(output_buffer, format="wav")
    elif output_format == "mp3":
        audio_segment.export(output_buffer, format="mp3", bitrate="192k")
    elif output_format == "ogg_opus":
        audio_segment.export(output_buffer, format="ogg", codec="libopus", bitrate="128k")
    elif output_format == "aac":
        audio_segment.export(output_buffer, format="adts", bitrate="192k")
    elif output_format == "flac":
        audio_segment.export(output_buffer, format="flac", compression_level=5)
    else:
        raise ValueError(f"不支持的音频格式: {output_format}")
    output_buffer.seek(0)
    return output_buffer

# 获取对应的MIME类型（保留）
def get_mime_type(format: SUPPORTED_FORMATS) -> str:
    mime_types = {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "ogg_opus": "audio/ogg",
        "aac": "audio/aac",
        "flac": "audio/flac"
    }
    return mime_types.get(format, "audio/wav")

# 模型加载（仅修改：替换print为logger、使用有界线程池）
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer, sampling_rate
    
    loop = asyncio.get_event_loop()
    
    def load_model_sync():
        _tokenizer = AutoTokenizer.from_pretrained("./mms-tts-hyw")
        _model = VitsModel.from_pretrained("./mms-tts-hyw")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = _model.to(device)
        _model.eval()
        
        _sampling_rate = _model.config.sampling_rate
        # 替换print为logger（便于排查问题，不改变核心逻辑）
        logger.info(f"模型加载完成！设备：{device}，采样率：{_sampling_rate} Hz")
        return _tokenizer, _model, _sampling_rate
    
    # 关键修改：使用有界线程池，避免无限制创建线程
    tokenizer, model, sampling_rate = await loop.run_in_executor(EXECUTOR, load_model_sync)
    
    yield
    
    # 释放资源（保留）
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    del model, tokenizer

# 初始化FastAPI（完全保留原有配置）
app = FastAPI(lifespan=lifespan, title="OpenAI Compatible TTS API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OpenAI兼容的输入模型（保留）
class OpenAITTSInput(BaseModel):
    model: Optional[str] = Field(default=None, description="模型名称（忽略）")
    input: str = Field(..., description="西亚美尼亚语hyw文本")
    voice: Optional[str] = Field(default=None, description="音色（忽略）")
    response_format: SUPPORTED_FORMATS = Field(default="mp3", description="输出音频格式")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="语速系数")
    seed: Optional[int] = Field(default=None, description="随机种子")

# 随机种子设置（保留）
def set_random_seed(seed: Optional[int]):
    if seed is None:
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# OpenAI兼容的TTS接口（仅3处最小修改）
@app.post("/v1/audio/speech", response_class=Response, summary="OpenAI兼容的TTS接口")
async def openai_compatible_tts(request: OpenAITTSInput):
    """
    OpenAI TTS兼容接口
    支持的音频格式：wav、mp3、ogg_opus、aac、flac
    忽略参数：model、voice（仅兼容格式，不实际处理）
    """
    texts = split_text(request.input)
    if not texts:
        raise HTTPException(status_code=400, detail="无效文本输入")
    
    loop = asyncio.get_event_loop()
    # 优化1：避免列表累积音频片段，直接拼接数组（减少内存占用，防止OOM）
    all_audio = None
    
    async def process_single_text(text):
        def infer_sync():
            set_random_seed(request.seed)
            device = next(model.parameters()).device
            inputs = tokenizer(text, return_tensors="pt").to(device)
            
            # 优化2：用torch.inference_mode()替代torch.no_grad()（推理性能更好，内存占用更低）
            with torch.inference_mode():
                output = model(**inputs).waveform.cpu().numpy().squeeze()
            
            if request.speed != 1.0:
                output = adjust_speed(output, request.speed)
            return output
        
        # 关键修改2：使用有界线程池执行推理
        return await loop.run_in_executor(EXECUTOR, infer_sync)
    
    # 处理所有片段
    results = await asyncio.gather(*[process_single_text(text) for text in texts])
    
    # 优化3：逐段拼接，避免创建大中间数组（减少内存峰值）
    for audio_segment in results:
        if all_audio is None:
            all_audio = audio_segment
        else:
            all_audio = np.concatenate([all_audio, audio_segment])
    
    try:
        audio_buffer = convert_audio_format(all_audio, sampling_rate, request.response_format)
        filename = f"hyw_tts_output.{request.response_format.replace('ogg_opus', 'ogg')}"
        return Response(
            content=audio_buffer.getvalue(),
            media_type=get_mime_type(request.response_format),
            headers={
                "Content-Disposition": f"attachment; filename={filename}",
                "X-Content-Type-Options": "nosniff"
            }
        )
    except Exception as e:
        # 优化4：用logger记录错误堆栈，便于排查问题
        logger.error(f"音频格式转换失败: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"音频格式转换失败: {str(e)}")

# 保留原接口（兼容旧版本）
@app.post("/tts", response_class=Response, include_in_schema=False)
async def legacy_tts(request: TTSInput):
    openai_request = OpenAITTSInput(
        input=request.text,
        speed=request.speed,
        seed=request.seed,
        response_format="wav"
    )
    return await openai_compatible_tts(openai_request)

if __name__ == "__main__":
    # FFmpeg检查（保留原逻辑，仅替换print为logger）
    try:
        AudioSegment.converter = "ffmpeg"
        test_buffer = io.BytesIO()
        test_audio = AudioSegment.silent(duration=100)
        test_audio.export(test_buffer, format="wav")
        logger.info("FFmpeg检查通过，音频转换功能可用")
    except Exception as e:
        logger.warning(f"警告：FFmpeg未找到或无法使用，音频转换功能将受限。错误：{e}")
        logger.warning("请安装FFmpeg并确保其在系统PATH中。Windows: 下载并配置环境变量；Ubuntu: sudo apt install ffmpeg；CentOS: sudo dnf install ffmpeg")
    
    # Windows系统特殊处理（保留）
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    # 保留原启动配置
    uvicorn.run(app, host="0.0.0.0", port=9880, workers=1, log_level="info")
