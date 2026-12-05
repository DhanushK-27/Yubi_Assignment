FROM python:3.12.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip==25.2 && \
    pip install --no-cache-dir -r requirements.lock && \
    pip install --no-cache-dir pytest==8.3.4

COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./

RUN python -m unittest discover -s tests -v

CMD ["python", "-m", "amm.cli", "run", "--steps", "3000", "--seeds", "5", "--output-dir", "/app/reports"]
