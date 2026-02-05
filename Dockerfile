#Usar Ubuntu como base
FROM ubuntu:latest

# Instalar Miniconda
RUN apt-get update && apt-get install -y wget && rm -rf /var/lib/apt/lists/*
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
RUN bash ~/miniconda.sh -b -p $HOME/miniconda
ENV PATH="/root/miniconda/bin:${PATH}"
RUN conda --version

COPY ./Entorno.yml /tmp/Entorno.yml

# RUN cat /tmp/env_linux.yml

# Instalar las bibliotecas de Deep Learning
RUN conda env create -n torch-gpu --file /tmp/Entorno.yml -y

# RUN conda install seaborn -y

# RUN pip install openpixl

# RUN apt get --upgrade git