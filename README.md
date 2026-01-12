conda create -n mms-tts python=3.9 -y

conda activate mms-tts./mms-tts

# Ubuntu/Debian 系统（大部分服务器用这个）
sudo apt update && sudo apt install -y ffmpeg

# 要是 CentOS 系统，换成这行：# 
sudo dnf install -y ffmpeg

pip install numpy fastapi uvicorn starlette pydantic torch transformers scipy librosa pydub

nohup python app.py > tts_log.txt 2>&1 &
