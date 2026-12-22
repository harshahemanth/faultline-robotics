FROM python:3.13-slim AS build
WORKDIR /build
COPY LICENSE pyproject.toml README.md PYPI.md ./
COPY src/faultline_robotics/ src/faultline_robotics/
RUN python -m pip --disable-pip-version-check wheel --wheel-dir /wheels '.[server,sim]'

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=disable
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglfw3 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 faultline && useradd --uid 10001 --gid 10001 --create-home faultline \
    && mkdir -p /data /state && chown faultline:faultline /data /state
COPY --from=build /wheels /wheels
RUN python -m pip --disable-pip-version-check install --no-index --find-links /wheels 'faultline-robotics[server,sim]' \
    && rm -rf /wheels
USER faultline
WORKDIR /home/faultline
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=4s --start-period=15s --retries=3 \
  CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8765/healthz',timeout=2).read()"
ENTRYPOINT ["faultline-robotics", "serve", "--root", "/data", "--db", "/state/history.sqlite3", "--host", "0.0.0.0"]
