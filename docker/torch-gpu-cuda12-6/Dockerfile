FROM pytorch/pytorch:2.9.0-cuda12.6-cudnn9-runtime

ENV PYTHONHASHSEED=0
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8

WORKDIR /workspace

COPY ./requirements-torch-gpu-cuda12-6.txt ./requirements.txt

RUN apt-get update \
    && apt-get install -y libgl1-mesa-dev \
    && apt-get install -y libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --upgrade pip \
    && pip install --no-cache-dir -r ./requirements.txt \
    && rm -rf ./requirements.txt

CMD [ "/bin/bash" ]
