# Multi-stage portable OCI Containerfile/Dockerfile for DynaLab / Upside (Podman & Docker compatible)
# GPLv2 engine artifacts live cleanly under /opt/dynalab

FROM docker.io/library/debian:bookworm-slim AS engine-builder

ARG ARCH=x86-64-v3

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libhdf5-dev \
    libeigen3-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY cmake ./cmake
COPY src ./src
COPY tests/cpp ./tests/cpp

RUN mkdir -p obj && cd obj && \
    cmake ../src \
      -DDEBUG=OFF \
      -DBUILD_TESTS=ON \
      -DARCH=${ARCH} && \
    make -j"$(nproc)" upside upside_calculation test_float4_simd && \
    ./test_float4_simd


FROM docker.io/library/python:3.11-slim-bookworm AS py-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      numpy \
      scipy \
      tables \
      prody \
      h5py \
      pydantic


FROM docker.io/library/python:3.11-slim-bookworm AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libhdf5-103-1 \
    libhdf5-hl-100 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UPSIDE_HOME=/opt/dynalab \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/opt/dynalab/obj:${PATH}" \
    PYTHONPATH="/opt/dynalab:/opt/dynalab/py:${PYTHONPATH}" \
    PYTHONUNBUFFERED=1

WORKDIR /opt/dynalab

COPY --from=py-builder /opt/venv /opt/venv
COPY --from=engine-builder /build/obj/upside ./obj/upside
COPY --from=engine-builder /build/obj/libupside.so ./obj/libupside.so
COPY --from=engine-builder /build/obj/test_float4_simd ./obj/test_float4_simd
COPY parameters ./parameters
COPY py ./py
COPY bg ./bg
COPY worker ./worker
COPY LICENSE ./LICENSE

CMD ["/opt/dynalab/obj/upside", "--version"]
