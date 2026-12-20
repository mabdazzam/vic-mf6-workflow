# syntax=docker/dockerfile:1.7

ARG VICMF6_IMAGE=vic-mf6:manuscript
FROM ${VICMF6_IMAGE}

USER root
# The VIC image driver runs the standalone VIC comparison (shale-hills/standalone.py).
RUN apt-get update \
    && apt-get install --yes --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && make -C /opt/vicmf6/src/vic/vic/drivers/image LOG_LVL=30 \
    && install -m 0755 /opt/vicmf6/src/vic/vic/drivers/image/vic_image.exe /opt/vicmf6/bin/ \
    && make -C /opt/vicmf6/src/vic/vic/drivers/image clean
ENV VIC_EXECUTABLE=/opt/vicmf6/bin/vic_image.exe MF6_EXECUTABLE=/opt/vicmf6/bin/mf6

COPY requirements-workflow.txt /opt/requirements-workflow.txt
RUN /opt/venv/bin/python -m pip install --no-cache-dir \
        --requirement /opt/requirements-workflow.txt \
    && rm -f /opt/requirements-workflow.txt

COPY . /opt/vic-mf6-workflow
RUN chown -R vicmf6 /opt/vic-mf6-workflow

USER vicmf6
WORKDIR /work
