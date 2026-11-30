# syntax=docker/dockerfile:1
#
# Multi-target Dockerfile for Annolid.
# Always build from the repository root so local changes and .dockerignore apply:
#   Lean GUI (default):  docker build -f docker/Dockerfile -t annolid .
#   Headless CLI:        docker build -f docker/Dockerfile --target headless -t annolid:headless .
#   NVIDIA CUDA GPU:     docker build -f docker/Dockerfile --target gpu -t annolid:gpu .

ARG PYTHON_VERSION=3.11
ARG CUDA_BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
ARG USER_NAME=annolid
ARG USER_ID=1000
ARG GROUP_ID=1000

# ---------------------------------------------------------------------------
# Shared CPU base image (Python + FFmpeg + OpenCV runtime libs + non-root user)
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS base

ARG USER_NAME
ARG USER_ID
ARG GROUP_ID

LABEL org.opencontainers.image.title="Annolid" \
      org.opencontainers.image.description="Annotation, instance segmentation, multi-animal tracking, and behavior analysis toolkit" \
      org.opencontainers.image.source="https://github.com/healthonrails/annolid" \
      org.opencontainers.image.licenses="CC-BY-NC-4.0"

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/annolid-venv \
    PATH="/opt/annolid-venv/bin:${PATH}"

RUN apt-get update -qq \
    && apt-get install -qq -y --no-install-recommends \
        ca-certificates \
        ffmpeg \
        git \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN if ! getent group "${GROUP_ID}" >/dev/null; then \
        groupadd --gid "${GROUP_ID}" "${USER_NAME}"; \
    fi \
    && if ! id -u "${USER_NAME}" >/dev/null 2>&1; then \
        existing_user="$(getent passwd "${USER_ID}" | cut -d: -f1 || true)"; \
        if [ -n "${existing_user}" ]; then \
            usermod -l "${USER_NAME}" -d "/home/${USER_NAME}" -m "${existing_user}"; \
        else \
            useradd --uid "${USER_ID}" --gid "${GROUP_ID}" --create-home --shell /bin/bash "${USER_NAME}"; \
        fi; \
    fi \
    && python -m venv "${VIRTUAL_ENV}" \
    && mkdir -p /workspace "/home/${USER_NAME}/.annolid" /opt/annolid-src \
    && chown -R "${USER_ID}:${GROUP_ID}" /workspace "/home/${USER_NAME}/.annolid"

WORKDIR /opt/annolid-src
COPY pyproject.toml README.md LICENSE ./
COPY annolid ./annolid
COPY docker/entrypoint.sh /usr/local/bin/annolid-entrypoint
RUN chmod 0755 /usr/local/bin/annolid-entrypoint

# ---------------------------------------------------------------------------
# Headless CLI target (`annolid-run` for servers, pipelines, and CI)
# ---------------------------------------------------------------------------
FROM base AS headless

ARG USER_NAME
ARG ANNOLID_HEADLESS_EXTRAS=""

RUN if [ -n "${ANNOLID_HEADLESS_EXTRAS}" ]; then \
        pip install ".[${ANNOLID_HEADLESS_EXTRAS}]"; \
    else \
        pip install .; \
    fi

ENV QT_QPA_PLATFORM=offscreen \
    MPLBACKEND=Agg \
    ANNOLID_DISABLE_BOT_AUTOSTART=1

USER ${USER_NAME}
WORKDIR /workspace
ENTRYPOINT ["annolid-run"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# NVIDIA CUDA GPU target (PyTorch >=2.5 + CUDA 12.4 + PySide6 GUI + tracking)
# ---------------------------------------------------------------------------
FROM ${CUDA_BASE_IMAGE} AS gpu

ARG USER_NAME=annolid
ARG USER_ID=1000
ARG GROUP_ID=1000
ARG ANNOLID_GPU_EXTRAS="gui,tracking"

LABEL org.opencontainers.image.title="Annolid (CUDA GPU)" \
      org.opencontainers.image.description="Annolid GPU-accelerated annotation, tracking, and analysis container" \
      org.opencontainers.image.source="https://github.com/healthonrails/annolid" \
      org.opencontainers.image.licenses="CC-BY-NC-4.0"

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    QT_API=pyside6 \
    QT_X11_NO_MITSHM=1

RUN apt-get update -qq \
    && apt-get install -qq -y --no-install-recommends \
        ca-certificates \
        ffmpeg \
        git \
        libdbus-1-3 \
        libegl1 \
        libfontconfig1 \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxcb-cursor0 \
        libxcb-icccm4 \
        libxcb-image0 \
        libxcb-keysyms1 \
        libxcb-randr0 \
        libxcb-render-util0 \
        libxcb-shape0 \
        libxcb-xfixes0 \
        libxcb-xinerama0 \
        libxext6 \
        libxkbcommon-x11-0 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN if ! getent group "${GROUP_ID}" >/dev/null; then \
        groupadd --gid "${GROUP_ID}" "${USER_NAME}"; \
    fi \
    && if ! id -u "${USER_NAME}" >/dev/null 2>&1; then \
        existing_user="$(getent passwd "${USER_ID}" | cut -d: -f1 || true)"; \
        if [ -n "${existing_user}" ]; then \
            usermod -l "${USER_NAME}" -d "/home/${USER_NAME}" -m "${existing_user}"; \
        else \
            useradd --uid "${USER_ID}" --gid "${GROUP_ID}" --create-home --shell /bin/bash "${USER_NAME}"; \
        fi; \
    fi \
    && mkdir -p /workspace "/home/${USER_NAME}/.annolid" /opt/annolid-src \
    && chown -R "${USER_ID}:${GROUP_ID}" /workspace "/home/${USER_NAME}/.annolid"

WORKDIR /opt/annolid-src
COPY pyproject.toml README.md LICENSE ./
COPY annolid ./annolid
COPY docker/entrypoint.sh /usr/local/bin/annolid-entrypoint
RUN chmod 0755 /usr/local/bin/annolid-entrypoint \
    && pip install ".[${ANNOLID_GPU_EXTRAS}]" \
    && python -c "import pathlib, shutil, cv2; shutil.rmtree(pathlib.Path(cv2.__file__).resolve().parent / 'qt' / 'plugins', ignore_errors=True)"

USER ${USER_NAME}
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/annolid-entrypoint"]
CMD ["annolid"]

# ---------------------------------------------------------------------------
# Default lean desktop GUI target (PySide6-Essentials + X11/offscreen support)
# ---------------------------------------------------------------------------
FROM base AS gui

ARG USER_NAME
ARG ANNOLID_EXTRAS="gui"

RUN apt-get update -qq \
    && apt-get install -qq -y --no-install-recommends \
        libdbus-1-3 \
        libegl1 \
        libfontconfig1 \
        libxcb-cursor0 \
        libxcb-icccm4 \
        libxcb-image0 \
        libxcb-keysyms1 \
        libxcb-randr0 \
        libxcb-render-util0 \
        libxcb-shape0 \
        libxcb-xfixes0 \
        libxcb-xinerama0 \
        libxkbcommon-x11-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install ".[${ANNOLID_EXTRAS}]" \
    && python -c "import pathlib, shutil, cv2; shutil.rmtree(pathlib.Path(cv2.__file__).resolve().parent / 'qt' / 'plugins', ignore_errors=True)"

ENV QT_API=pyside6 \
    QT_X11_NO_MITSHM=1

USER ${USER_NAME}
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/annolid-entrypoint"]
CMD ["annolid"]
