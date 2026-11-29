# CPU inference image. Works on Hugging Face Spaces (Docker SDK) and any container host.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    NMT_DEVICE=cpu NMT_THREADS=2

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements-serve.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements-serve.txt

COPY --chown=user nmt/ nmt/
COPY --chown=user app/ app/
COPY --chown=user artifacts/model.pt artifacts/tokenizer.json artifacts/
COPY --chown=user results/ results/

USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:7860/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
