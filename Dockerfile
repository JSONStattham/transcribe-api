FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn python-multipart faster-whisper

COPY app.py /app/app.py

ENV MODEL_SIZE=small
ENV COMPUTE_TYPE=int8
ENV THREADS=4
ENV PORT=8000

EXPOSE 8000
CMD ["bash", "-lc", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
