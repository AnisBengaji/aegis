# Aegis — reproducible container for the detection + analyst + response pipeline.
# Ollama runs on the host; pass its URL in. Enforcement (nftables) needs the
# host network and NET_ADMIN; by default the container runs dry-run.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY aegis_run.py aegis_sensor.py aegis.toml ./

ENV PYTHONUNBUFFERED=1
# models/, kb/ and data/ are mounted at runtime, not baked in:
#   docker run --rm -e OLLAMA_URL=http://HOST:11434 \
#     -v $PWD/models:/app/models -v $PWD/kb:/app/kb -v $PWD/data:/app/data \
#     aegis python aegis_run.py --limit 10
ENTRYPOINT ["python"]
CMD ["aegis_run.py", "--limit", "10"]

