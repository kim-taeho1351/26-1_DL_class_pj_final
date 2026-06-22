import os
import sys
import torch
import transformers
from transformers import pipeline, AutoProcessor, ClapModel, AutoModelForCausalLM, AutoTokenizer
from diffusers import DiffusionPipeline
import gradio as gr
import librosa
import numpy as np


# 1. 크로스 플랫폼 하드웨어 가속 자동 설정 (Mac/Win/Linux 호환)
if torch.cuda.is_available():
    # NVIDIA GPU 환경 (Linux, Windows)
    device = "cuda"
    model_dtype = torch.bfloat16
    diffusion_dtype = torch.float16
    print("NVIDIA GPU 가속 활성화 (CUDA/bfloat16/fp16)")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    # Apple Silicon Mac 환경 (M1, M2, M3 등)
    device = "mps"
    model_dtype = torch.float32  # MPS 안정성을 위해 float32 권장
    diffusion_dtype = torch.float32
    print("Apple Silicon Mac 가속 활성화 (MPS)")
else:
    # CPU 전용 환경
    device = "cpu"
    model_dtype = torch.float32
    diffusion_dtype = torch.float32
    print("CPU 컴퓨팅 활성화")

# 2. 허깅페이스 오프라인 플래그 제거 및 모델 ID 정의
print("파운데이션 모델 체크 및 다운로드 시작...")

CLAP_MODEL_ID = "laion/clap-htsat-fused"
WHISPER_MODEL_ID = "openai/whisper-base"
QWEN_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SDXL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

# [2-1] CLAP 로드
clap_model = ClapModel.from_pretrained(CLAP_MODEL_ID).to(device)
clap_processor = AutoProcessor.from_pretrained(CLAP_MODEL_ID)

# [2-2] Whisper (STT) 파이프라인 구축
whisper_pipe = pipeline(
    "automatic-speech-recognition", 
    model=WHISPER_MODEL_ID,
    device=device,
    # 전달 프롬프트를 위해 영어 텍스트 출력 강제
    generate_kwargs={"language": "en", "task": "transcribe"}
)

# [2-3] Qwen2.5-7B-Instruct LLM 로드 (디바이스 매핑 최적화)
if device == "cuda":
    qwen_model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL_ID, torch_dtype=model_dtype, device_map="auto")
else:
    # Mac/CPU 환경은 직접 device 할당
    qwen_model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL_ID, torch_dtype=model_dtype).to(device)
qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
qwen_pipe = pipeline("text-generation", model=qwen_model, tokenizer=qwen_tokenizer)

# [2-4] Stable Diffusion XL 1.0 로드
sdxl_pipe = DiffusionPipeline.from_pretrained(
    SDXL_MODEL_ID, 
    torch_dtype=diffusion_dtype
)
sdxl_pipe.to(device)

print("모든 파운데이션 모델 로드 및 메모리 적재 완료!")

# 3. 핵심 멀티모달 파이프라인 연산 함수
def process_audio_pipeline(audio_path):
    if audio_path is None:
        return "음성 파일을 업로드하거나 마이크로 녹음해주세요.", None, None
    
    print("[오디오 데이터 정렬] 모델별 샘플링 레이트 변환 중...")
    audio_data_48k, _ = librosa.load(audio_path, sr=48000)  # CLAP 전용 (48kHz)
    audio_data_16k, _ = librosa.load(audio_path, sr=16000)  # Whisper 전용 (16kHz)
    
    print("[1단계] CLAP 및 Whisper 분석 레이어 가동...")
    
    # [CLAP] 오디오 토큰 기반 공간/환경 제로샷 분류
    candidate_places = [
        "cinematic battlefield during a fierce war", 
        "active military combat zone with explosions", 
        "destroyed urban city under attack", 
        "inside a quiet kitchen", 
        "deep quiet natural forest"
    ]
    inputs_place = clap_processor(audio=audio_data_48k, text=candidate_places, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs_place = clap_model(**inputs_place)
    detected_place = candidate_places[torch.argmax(outputs_place.logits_per_audio[0]).item()]
    
    # [CLAP] 오디오 토큰 기반 분위기 제로샷 분류
    candidate_moods = [
        "intense, dramatic, epic and full of terror", 
        "dark, eerie, scary and cinematic", 
        "peaceful and calm", 
        "energetic and chaotic"
    ]
    inputs_mood = clap_processor(audio=audio_data_48k, text=candidate_moods, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs_mood = clap_model(**inputs_mood)
    detected_mood = candidate_moods[torch.argmax(outputs_mood.logits_per_audio[0]).item()]
    
    # [Whisper] 언어 주파수 디코딩 (STT)
    whisper_result = whisper_pipe(audio_data_16k)
    spoken_text = whisper_result["text"]
    if not spoken_text.strip():
        spoken_text = "(No dialogue detected, environmental sounds only)"
        
    print("[2단계] Qwen-7B 컨텍스트 추론 및 프롬프트 최적화...")
    analysis_report = f"- [Audio Environment]: {detected_place}\n- [Sound Mood]: {detected_mood}\n- [Spoken Transcript]: '{spoken_text}'"
    
    # CLIP의 77토큰 제한 규칙을 준수하기 위해 60단어 이하로 엄격 제한
    messages = [
        {
            "role": "system", 
            "content": (
                "You are a master prompt engineer for Stable Diffusion. Synthesize the given audio analysis into a high-quality, concise image prompt. "
                "It must be strictly UNDER 60 tokens, focusing on core visual keywords. Ignore raw long screaming text like 'Aaa' and convert it to visual action. "
                "Output ONLY the prompt in English."
            )
        },
        {
            "role": "user", 
            "content": f"Create a short, powerful visual prompt UNDER 60 tokens based on this data:\n\n{analysis_report}\n\nPrompt:"
        }
    ]
    
    qwen_outputs = qwen_pipe(messages, max_new_tokens=60, clean_up_tokenization_spaces=False)
    generated_prompt = qwen_outputs[0]['generated_text'][-1]['content'].strip()
    
    print("[3단계] SDXL 이미지 합성 디퓨전 모델 실행")
    image = sdxl_pipe(
        prompt=generated_prompt, 
        num_inference_steps=30, 
        guidance_scale=7.5
    ).images[0]
    
    return analysis_report, generated_prompt, image

# 4. Gradio 웹 인터페이스 UI 빌더
with gr.Blocks(title="Sound-to-Image 파이프라인 데모") as demo:
    gr.Markdown("## Auditory Context-Driven Sound-to-Image Pipeline")
    gr.Markdown(
        "음성 신호만으로 상황적 맥락을 파악하고 이미지로 시각화하는 통합 멀티모달 데모 시스템"
    )
    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(sources=["upload", "microphone"], type="filepath", label="오디오 파일 업로드 또는 마이크 녹음")
            submit_btn = gr.Button("사운드 분석 및 시나리오 시각화 시작", variant="primary")
        with gr.Column():
            audio_analysis_out = gr.Textbox(label="1단계: 청각 맥락 분석 결과 (CLAP & Whisper)", lines=5)
            prompt_out = gr.Textbox(label="2단계: LLM 최적화 이미지 프롬프트 (Qwen)", lines=4)
    with gr.Row():
        image_out = gr.Image(label="3단계: 최종 시각화 결과물 (Stable Diffusion XL)")
        
    submit_btn.click(
        fn=process_audio_pipeline, 
        inputs=[audio_input], 
        outputs=[audio_analysis_out, prompt_out, image_out]
    )

if __name__ == "__main__":
    # 외부 접근 허용을 위한 호스트 설정 및 기본 포트 기동
    demo.launch(server_name="0.0.0.0", server_port=7860)