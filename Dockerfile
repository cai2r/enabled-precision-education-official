FROM python:3.10

ARG PYVISAGE_ACCESS_TOKEN

RUN apt-get update && apt-get install -y \
    libglu1-mesa freeglut3-dev && \
    rm -rf /var/lib/apt/lists/*
    # ca-certificates \
    # curl \
    # gnupg \
    # lsb-release \
    # git && \


# RUN curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg

# RUN echo \
#   "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] https://download.docker.com/linux/ubuntu \
#   $(lsb_release -cs) stable" | tee /etc/apt/sources.list.d/docker.list > /dev/null

# RUN apt-get update && apt-get install -y docker-ce-cli


ARG PYVISAGE_PYPI_TOKEN
RUN pip install numpy>=1.19.5
RUN pip install -i https://__token__:${PYVISAGE_ACCESS_TOKEN}@dev.accelerator.visageimaging.com/api/v4/projects/38/packages/pypi/simple visage==7.1.18.4024

COPY requirements.txt /requirements.txt
RUN pip install --upgrade pip && pip install -r /requirements.txt


COPY ./src ./src
COPY ./data /data
COPY inference.py inference.py
COPY settings.py settings.py

ARG AZURE_API_KEY
ENV AZURE_API_KEY=$AZURE_API_KEY

ENTRYPOINT [ "python" , "inference.py" ]