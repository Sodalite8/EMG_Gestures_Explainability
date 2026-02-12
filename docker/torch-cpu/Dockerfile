FROM python:3.11.14

ENV PYTHONHASHSEED=0

WORKDIR /workspace

COPY ./requirements-torch-cpu.txt ./requirements.txt

RUN apt-get update \
    && apt-get install -y libgl1-mesa-dev \
    && apt-get install -y libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --upgrade pip \
    && pip install --no-cache-dir -r ./requirements.txt \
    && rm -rf ./requirements.txt

CMD [ "/bin/bash" ]
