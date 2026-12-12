# The simulation and expert validation app (app/), for a server: CPU-only PyTorch, the exact versions of uv.lock
# for everything else. Data, runs and the validation folder are mounted (compose.yaml); see app/README.md "Deploy".
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Jakarta UV_NO_CACHE=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/thesis
COPY pyproject.toml uv.lock ./
# uv.lock resolves torch to CUDA wheels on Linux; a server without a GPU takes the CPU wheels of the same versions.
RUN uv export --frozen --no-dev --extra app --no-emit-project --no-hashes --no-header --no-annotate \
        --format requirements-txt -o /tmp/all.txt \
    && grep -vE '^(torch|torchvision|triton|nvidia-|cuda-)' /tmp/all.txt > /tmp/requirements.txt \
    && torch=$(grep -oE '^torch==[0-9.]+' /tmp/all.txt | head -1) \
    && vision=$(grep -oE '^torchvision==[0-9.]+' /tmp/all.txt | head -1) \
    && uv pip install --system --index-url https://download.pytorch.org/whl/cpu "$torch" "$vision" \
    && uv pip install --system -r /tmp/requirements.txt \
    && python -c "import torch; assert not torch.cuda.is_available(); print('torch', torch.__version__)"

COPY . .
ENV PYTHONPATH=/srv/thesis/src
ARG APP_COMMIT=unknown
ENV THESIS_APP_COMMIT=${APP_COMMIT}

RUN useradd --uid 1000 --create-home app
USER app
EXPOSE 8601
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8601/_stcore/health', timeout=5)"
CMD ["streamlit", "run", "app/server.py"]
