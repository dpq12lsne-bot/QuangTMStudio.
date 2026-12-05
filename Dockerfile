FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Cai FFmpeg + Font ho tro day du tieng Viet khi gan cung phu de/watermark
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    aria2 \
    fonts-dejavu-core \
    fonts-liberation \
    fontconfig \
    ca-certificates \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

# Tao user UID 1000 de tuong thich 100% voi cloud Docker va bao mat
RUN useradd -m -u 1000 user

WORKDIR /app

COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip yt-dlp && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user app.py /app/app.py
COPY --chown=user:user index.html /app/index.html

RUN mkdir -p uploads outputs cache/tts_cache cache/trans_cache cache/jobs_store temp previews && \
    chown -R user:user /app && \
    chmod -R 775 /app

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
