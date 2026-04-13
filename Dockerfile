FROM python:3.12-slim

WORKDIR /app

# Install system dependencies for aiortc (libavcodec, libavformat, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libswresample-dev \
    libopus-dev \
    libvpx-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY main.py .
COPY src/ ./src/
COPY tools/ ./tools/
COPY utils/ ./utils/
COPY data/ ./data/
COPY entrypoint.sh .

# Make entrypoint executable
RUN chmod +x entrypoint.sh

# Create non-root user
RUN groupadd -r app && useradd -r -d /app -g app app
RUN chown -R app:app /app
USER app

EXPOSE 8080

ENTRYPOINT ["./entrypoint.sh"]
CMD ["python", "main.py"]
