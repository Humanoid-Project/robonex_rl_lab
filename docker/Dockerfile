ARG ISAACLAB_IMAGE=nvcr.io/nvidia/isaac-lab:2.3.2
FROM ${ISAACLAB_IMAGE}

ARG ROBONEX_RL_LAB_PATH=/workspace/robonex_rl_lab
ENV ROBONEX_RL_LAB_PATH=${ROBONEX_RL_LAB_PATH}

COPY . ${ROBONEX_RL_LAB_PATH}

RUN ${ISAACLAB_PATH}/isaaclab.sh -p -m pip install -e ${ROBONEX_RL_LAB_PATH}/source/robonex_walking

WORKDIR ${ROBONEX_RL_LAB_PATH}
