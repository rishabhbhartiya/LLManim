# LLManim in a box: no local Manim/Cairo/Pango/ffmpeg install needed.
#
#   docker build -t llmanim .                      # lean image, no LaTeX (~1 GB less)
#   docker build -t llmanim --build-arg WITH_LATEX=1 .   # + LaTeX for true typesetting
#
#   docker run --rm -v "$PWD/out:/work/llmanim_output" llmanim demo attention
#   docker run --rm llmanim doctor
#
# Without LaTeX, LLManim automatically renders math with its Pango/Unicode fallback.
FROM python:3.11-slim

ARG WITH_LATEX=0

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        ffmpeg build-essential pkg-config libcairo2-dev libpango1.0-dev \
 && if [ "$WITH_LATEX" = "1" ]; then \
        apt-get install -y --no-install-recommends \
            texlive-latex-base texlive-latex-extra texlive-fonts-recommended \
            texlive-fonts-extra texlive-science dvisvgm; \
    fi \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src
RUN pip install --no-cache-dir .

WORKDIR /work
ENTRYPOINT ["llmanim"]
CMD ["--help"]
