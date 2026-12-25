FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY configs/ ./configs/
COPY masking/ ./masking/
COPY splits/ ./splits/
COPY blind_reannotation/ ./blind_reannotation/
COPY results/ ./results/
COPY src/ ./src/
COPY tests/ ./tests/
COPY DATA_AVAILABILITY.md LICENSE ./

RUN pip install --no-deps -e . \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

CMD ["sh", "-c", "python -m coding_kids.verify_release && pytest -q"]
