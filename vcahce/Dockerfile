FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git python3 python3-dev python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --upgrade pip poetry

WORKDIR /workspace/vcahce
COPY . .
RUN poetry install --with benchmarks --no-ansi \
    && chmod +x run_benchmark.sh

ENTRYPOINT ["./run_benchmark.sh", "--python", "python3"]
CMD ["--help"]
