# ベースイメージ（docker-compose.yml の build.args で切り替える）
#   CPU       : python:3.11.14
#   CUDA 12.6 : pytorch/pytorch:2.9.0-cuda12.6-cudnn9-runtime
#   CUDA 13.0 : pytorch/pytorch:2.9.0-cuda13.0-cudnn9-runtime
ARG BASE_IMAGE=python:3.11.14
FROM ${BASE_IMAGE}

# open-cvのためにlibglを追加
RUN apt-get update \
&&  apt-get install -y --no-install-recommends \
    libgl1-mesa-dev \
    libglib2.0-0 \
&&  rm -rf /var/lib/apt/lists/*

# 対象の環境のrequirements.txtをコピー（docker-compose.yml の build.args で切り替える）
#   CPU       : requirements-cpu.txt
#   CUDA 12.6 : requirements-cuda126.txt
#   CUDA 13.0 : requirements-cuda130.txt
ARG REQUIREMENTS=requirements-cpu.txt
COPY ./${REQUIREMENTS} ./requirements.txt

# requirements.txtをもとに追加のパッケージをインストール
RUN pip install --upgrade pip \
&&  pip install --no-cache-dir -r ./requirements.txt \
&&  rm -rf ./requirements.txt
