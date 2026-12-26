FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/

# Train artifacts during container build (or mount pre-trained artifacts/)
RUN python -m src.train

EXPOSE 8001
CMD ["uvicorn", "src.inference_api:app", "--host", "0.0.0.0", "--port", "8001"]
