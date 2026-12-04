FROM python:3.11-slim
WORKDIR /work
RUN pip install --no-cache-dir fastapi==0.115.12 uvicorn==0.34.3
COPY chat.py tools.py index.html .
