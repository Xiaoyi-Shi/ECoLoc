FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG M2FTRANS_REV=03a0b28ae03ad1a7dea5fb874c7b47c1439caa34
ARG ECLARE_REV=516e22d0403301328f67168e273830ccecdf984c
ARG VESSELFM_REV=d33b952223220fb40caa1f4daa4b627256de9508
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    PYTHONPATH=/opt/M2FTrans/M2FTrans_v1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY docker/infer/constraints.txt /opt/constraints.txt
RUN python -m pip uninstall -y ninja \
    && python -m pip install --no-cache-dir -c /opt/constraints.txt \
      numpy==2.1.2 scipy==1.15.3 nibabel==5.3.2 antspyx==0.6.3 \
      brainles-preprocessing==0.6.13 brainles-hd-bet==0.0.11 monai==1.3.2 PyYAML==6.0.2 \
    && python -m pip check

RUN mkdir -p /opt/M2FTrans /opt/third-party/eclare /opt/licenses \
    && curl -fsSL --retry 3 "https://codeload.github.com/Jun-Jie-Shi/M2FTrans/tar.gz/${M2FTRANS_REV}" \
       | tar xz --strip-components=1 -C /opt/M2FTrans \
    && curl -fsSL --retry 3 "https://codeload.github.com/sremedios/ECLARE/tar.gz/${ECLARE_REV}" \
       | tar xz --strip-components=1 -C /opt/third-party/eclare \
    && curl -fsSL --retry 3 "https://raw.githubusercontent.com/bwittmann/vesselFM/${VESSELFM_REV}/LICENSE" \
       -o /opt/licenses/vesselFM-LICENSE \
    && python -m venv --system-site-packages /opt/eclare \
    && /opt/eclare/bin/python -m pip install --no-cache-dir -c /opt/constraints.txt \
       numpy==1.26.4 scipy==1.11.4 radifox-utils==1.0.3 /opt/third-party/eclare \
    && test "$(python -c 'import torch; print(torch.__file__)')" = \
            "$(/opt/eclare/bin/python -c 'import torch; print(torch.__file__)')" \
    && python -c 'import scipy, torch; assert scipy.__version__ == "1.15.3" and torch.version.cuda == "12.4"' \
    && /opt/eclare/bin/python -c 'import scipy, torch, eclare; assert scipy.__version__ == "1.11.4" and torch.version.cuda == "12.4"' \
    && /opt/eclare/bin/run-eclare --help >/dev/null

WORKDIR /opt/ecoloc
COPY docker/common/*.py docker/infer/*.py docker/infer/model.yaml ecoloc/backend/model_registry.py ./
RUN python -m compileall -q /opt/ecoloc /opt/M2FTrans/M2FTrans_v1 \
    && python -c 'from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor; from models import fusiontrans; import infer' \
    && python m2ftrans.py --self-test \
    && python entrypoint.py capabilities

# ECLARE's pinned source tree is already in /opt/third-party/eclare.
COPY LICENSE /opt/licenses/ECoLoc-LICENSE
COPY docker/infer/Dockerfile docker/infer/constraints.txt /opt/sources/ecoloc/
RUN set -eu; \
    mkdir -p /opt/sources; \
    cd /opt/sources; \
    curl -fsSL --retry 3 -o brainles_hd_bet-0.0.11.tar.gz \
      https://files.pythonhosted.org/packages/20/b1/0c401bd78d85d69f99f696155b675659c5f96fe824ba374a4bd411cfbfc6/brainles_hd_bet-0.0.11.tar.gz; \
    echo '2666f3515eca0df9a0d6e008321f77ba22ba5a5e2c3a6f8d904f49487940e53e  brainles_hd_bet-0.0.11.tar.gz' | sha256sum --check; \
    curl -fsSL --retry 3 -o "vesselFM-${VESSELFM_REV}.tar.gz" \
      "https://codeload.github.com/bwittmann/vesselFM/tar.gz/${VESSELFM_REV}"

ENTRYPOINT ["/opt/conda/bin/python", "/opt/ecoloc/entrypoint.py"]
CMD ["capabilities"]
