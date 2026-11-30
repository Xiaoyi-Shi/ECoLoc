FROM ubuntu:22.04 AS filters
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG SEM_REV=8c5a5d5be5a335fafdc013fb0654ae5d8e263ee6
ARG RVX_REV=1ea2647271f7601a6c6af3c60f2d23878f828dc3
ARG BUILD_JOBS=4
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential cmake curl ca-certificates libinsighttoolkit5-dev libfftw3-dev \
      libexpat1-dev libgdcm-tools dcmtk && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /src/sem /src/rvx \
    && curl -fsSL --retry 3 "https://codeload.github.com/Slicer/SlicerExecutionModel/tar.gz/${SEM_REV}" \
       | tar xz --strip-components=1 -C /src/sem \
    && curl -fsSL --retry 3 "https://codeload.github.com/R-Vessel-X/SlicerRVXVesselnessFilters/tar.gz/${RVX_REV}" \
       | tar xz --strip-components=1 -C /src/rvx \
    && cmake -S /src/sem -B /build/sem -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
        -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    && cmake --build /build/sem --parallel "${BUILD_JOBS}"

COPY docker/tools/CMakeLists.txt /src/CMakeLists.txt
RUN cmake -S /src -B /build/rvx -DCMAKE_BUILD_TYPE=Release \
        -DSlicerExecutionModel_DIR=/build/sem -DCMAKE_INSTALL_PREFIX=/opt/rvx \
    && cmake --build /build/rvx --parallel "${BUILD_JOBS}" && cmake --install /build/rvx \
    && install -Dm644 /src/rvx/LICENSE /opt/licenses/RVX-LICENSE \
    && install -Dm644 /src/sem/License.txt /opt/licenses/SlicerExecutionModel-LICENSE

FROM ubuntu:22.04
ENV LD_LIBRARY_PATH=/opt/rvx/lib PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3-venv ca-certificates dcm2niix pigz libinsighttoolkit5.2 libfftw3-single3 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir \
        numpy==1.26.4 scipy==1.15.3 nibabel==5.3.2 pydicom==3.0.1 SimpleITK==2.5.3

# Use the official Jammy non-setuid package and verify the pinned download.
RUN set -eu; \
    arch="$(dpkg --print-architecture)"; \
    case "$arch" in \
      amd64) checksum=94d913c3a4baf599798b002f0c4283047c638f764b879529f17b63a4dfa9dbd5 ;; \
      arm64) checksum=1027a9d95fe8b2773c8c1ca5a898c6bbcdaf050365faa53f3ec4826a9654a909 ;; \
      *) echo "Apptainer Jammy package unavailable for $arch" >&2; exit 1 ;; \
    esac; \
    apt-get update; \
    apt-get install -y --no-install-recommends curl; \
    curl -fsSL --retry 3 -o /tmp/apptainer.deb \
      "https://ppa.launchpadcontent.net/apptainer/ppa/ubuntu/pool/main/a/apptainer/apptainer_1.5.5-1~jammy_${arch}.deb"; \
    echo "$checksum  /tmp/apptainer.deb" | sha256sum --check; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      /tmp/apptainer.deb squashfuse fuse2fs fuse3 uidmap fakeroot; \
    apt-get purge -y --auto-remove curl; \
    rm -rf /tmp/apptainer.deb /var/lib/apt/lists/*; \
    apptainer --version

COPY --from=filters /opt/rvx /opt/rvx
COPY --from=filters /opt/licenses /opt/licenses
WORKDIR /opt/ecoloc
COPY docker/common/*.py docker/tools/*.py ecoloc/backend/dicom_worker.py ./
RUN /opt/venv/bin/python -m compileall -q /opt/ecoloc \
    && /opt/venv/bin/python -c 'import nibabel, pydicom, SimpleITK, scipy' \
    && /opt/venv/bin/python entrypoint.py capabilities \
    && command -v dcm2niix \
    && for filter in Frangi Jerman Meijering OOF Sato Zhang; do "/opt/rvx/bin/${filter}Vesselness" --xml >/dev/null || exit; done

# Ship the RVX build inputs and the exact Ubuntu source package for its FFTW dependency.
COPY LICENSE /opt/licenses/ECoLoc-LICENSE
COPY docker/tools/Dockerfile docker/tools/CMakeLists.txt /opt/sources/ecoloc/
COPY --from=filters /src/rvx /opt/sources/rvx
COPY --from=filters /src/sem /opt/sources/slicer-execution-model
RUN set -eu; \
    source_list=/etc/apt/sources.list.d/ecoloc-sources.list; \
    sed -n 's/^deb /deb-src /p' /etc/apt/sources.list > "$source_list"; \
    apt-get -o Acquire::Retries=3 update; \
    install -d -o _apt /opt/sources/fftw3; \
    cd /opt/sources/fftw3; \
    apt-get -o Acquire::Retries=3 source --download-only \
      "fftw3=$(dpkg-query -W -f='${source:Version}' libfftw3-single3)"; \
    chown root:root . ./*; \
    rm -rf "$source_list" /var/lib/apt/lists/*

ENTRYPOINT ["/opt/venv/bin/python", "/opt/ecoloc/entrypoint.py"]
CMD ["capabilities"]
