FROM python:3.11-slim
WORKDIR /work
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend
COPY frontend ./frontend
COPY artifacts ./artifacts
CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
