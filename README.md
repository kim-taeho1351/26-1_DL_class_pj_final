# Auditory Context-Driven Sound-to-Image Pipeline

This project is an integrated multimodal reasoning and visualization system designed to validate the limits of an AI model's capability to accurately grasp ambient situations and auditory context given only raw audio signals.

## Motivation
- **Validating Auditory Context Reasoning**: Going beyond the conventional Speech-to-Text (STT) level that merely transcribes words, this project aims to comprehensively infer the non-verbal contexts (such as location and atmosphere) embedded within sounds to visually reconstruct the original narrative into images.
- **Ensemble of Lightweight Specialized Models**: Instead of relying on a single large-scale multi-modal model (e.g., Qwen2-Audio), we purposely decoupled the architecture into an environmental analysis layer (**CLAP**) and a speech cognition layer (**Whisper**). This expert-splitting approach maximizes the resolution and precision of audio data analysis within constrained local computing resources.

## System Architecture

1. **[Phase 1] Local Audio Precision Analysis Layer**
   - **LAION CLAP (48kHz)**: Analyzes the frequency patterns of non-verbal audio signals to classify the optimal environment (location) and sound mood using a zero-shot, multi-choice targeting mechanism.
   - **OpenAI Whisper (16kHz)**: Performs robust Speech-to-Text (STT) by focusing on verbal frequencies (dialogue, screaming) hidden beneath heavy background noise, forcing the final transcribed text into English.
2. **[Phase 2] LLM Contextual Inference & Prompt Optimization Layer**
   - **Qwen2.5-7B-Instruct**: Fuses the heterogeneous data points fetched from the audio analysis layer to reconstruct the coherent context. To comply with Stable Diffusion XL's strict 77-token input limit, it re-engineers the raw analysis into a highly dense, visual-keyword-centric prompt strictly under 50 words.
3. **[Phase 3] High-Resolution Image Accelerated Synthesis Layer**
   - **Stable Diffusion XL (SDXL 1.0)**: Takes the optimized prompt from the LLM to perform hardware-accelerated diffusion processing, synthesizing a cinematic high-resolution image that perfectly reflects the acoustic identity, and renders it onto the Web UI.

## Cross-Platform Hardware Acceleration
This system automatically detects your execution environment to activate the most optimal backend acceleration:
- **NVIDIA GPU (Windows, Linux)**: Runs under `CUDA` acceleration mode using `bfloat16` / `float16` mixed-precision operations.
- **Apple Silicon (macOS M1/M2/M3)**: Runs under `MPS` (Metal Performance Shaders) acceleration mode.
- **Standard PC / Laptops**: Automatically falls back to a safe `CPU` execution mode if no compatible dedicated GPU is detected.

---

## Installation & Quick Starts

### 1. Repository Clone
```bash
git clone [https://github.com/your-username/my-sound-image-pipeline.git](https://github.com/your-username/my-sound-image-pipeline.git)

cd my-sound-image-pipeline
```

### 2. Environment Setup & Dependency Installation
Please activate your virtual environment according to your operating system and install the required packages.

### Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python demo.py
```

### Execution Note: Upon initial launch, the script will automatically and securely download the foundational model weights (approximately 21GB in total) directly from the Hugging Face Hub. Please ensure a stable network connection and sufficient disk space beforehand. Once downloaded, the models will boot instantly using local cache directories.

### 4. Web Interface Access
Once the models are successfully loaded into memory, the local server URL will be printed on your terminal. Open your web browser and navigate to the link below to test the pipeline using the intuitive Gradio UI.
- Gradio URL: http://localhost:7860