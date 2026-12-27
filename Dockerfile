FROM python:3.14.4-slim-bookworm@sha256:fc74d22ffd0d5ac395a4b7bdda75a4539758862c49ebf3005647084631e63789 AS python-base

FROM --platform=$BUILDPLATFORM node:24.22.3-bookworm-slim@sha256:873f586f3794f52281bd039bf02c048a0be08fde619338f9941bad1eb6b34530 AS browser-assets
USER node
WORKDIR /home/node
COPY --chown=node:node deploy/web/package.json deploy/web/package-lock.json ./
RUN npm ci --include=dev --omit=optional --ignore-scripts --no-audit --no-fund
COPY --chown=node:node deploy/web/build.mjs ./
COPY --chown=node:node src/regimex/web/*.js ./web/
RUN --network=none node build.mjs web dist

FROM python-base AS locked-environment
COPY --from=ghcr.io/astral-sh/uv:0.13.0@sha256:cdc6093146eb3ff6a40107b38f008b789e050e77ad87865e381d9917da55a168 /uv /build/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build
COPY pyproject.toml uv.lock .python-version ./

FROM locked-environment AS builder
RUN --mount=type=cache,target=/root/.cache/uv \
    ./uv sync --locked --only-group build --no-install-project
COPY README.md LICENSE ./
COPY src/regimex ./src/regimex
COPY --from=browser-assets /home/node/dist/ ./src/regimex/web/
# Install only the wheel here. Its console script uses the same interpreter path as the runtime.
RUN --network=none ./uv build --python /opt/venv/bin/python --no-build-isolation --wheel \
    && ./uv pip install --no-cache --no-deps --compile-bytecode \
        --python /opt/venv/bin/python --prefix=/application dist/*.whl

FROM locked-environment AS report-assets
RUN --mount=type=cache,target=/root/.cache/uv \
    ./uv sync --locked --no-default-groups --extra viz --no-install-project

FROM python-base AS service-base
ENV PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Docker copies image contents into fresh named volumes during container creation.
# Keep shared mountpoints empty so simultaneous consumers only inherit the directory owner.
RUN useradd --uid 10001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin regimex \
    && install -d -o regimex -g regimex /data /work /coordination /operator-output
WORKDIR /work
# Install dependencies in place so source edits leave the large CPU layer untouched.
# The build tools and lock files are mounted only for the duration of each sync.
RUN --mount=from=locked-environment,source=/build,target=/work \
    --mount=type=cache,target=/root/.cache/uv \
    UV_PROJECT_ENVIRONMENT=/opt/venv ./uv sync --locked --no-install-project --no-default-groups \
    --link-mode=copy --no-python-downloads --compile-bytecode --extra service --extra s3
ENTRYPOINT ["regimex"]
CMD ["--help"]

FROM service-base AS api
COPY --from=report-assets /opt/venv/lib/python3.14/site-packages/plotly/package_data/plotly.min.js /opt/venv/lib/python3.14/site-packages/regimex/web/vendor/
COPY --from=report-assets /opt/venv/lib/python3.14/site-packages/plotly-*.dist-info/licenses/LICENSE.txt /opt/venv/lib/python3.14/site-packages/regimex/web/vendor/
COPY --from=builder /application/ /opt/venv/
USER 10001:10001

FROM service-base AS worker
RUN --mount=from=locked-environment,source=/build,target=/work \
    --mount=type=cache,target=/root/.cache/uv \
    UV_PROJECT_ENVIRONMENT=/opt/venv ./uv sync --locked --no-install-project --no-default-groups \
    --link-mode=copy --no-python-downloads --extra service --extra s3 --extra ml --extra viz
COPY --from=builder /application/ /opt/venv/
USER 10001:10001

# Matching-major native clients come from the exact deployed PostgreSQL image.
# Their private non-glibc libraries affect only the native tool subprocess.
FROM postgres:16.15-bookworm@sha256:d81f7b51697014367236d07ec58b54153fc28f828b72bf247fe5c7487520bcb0 AS postgres-clients
RUN mkdir -p /opt/pg16/bin /opt/pg16/lib \
    && cp /usr/lib/postgresql/16/bin/pg_dump /usr/lib/postgresql/16/bin/pg_restore /opt/pg16/bin/ \
    && for client in /opt/pg16/bin/*; do \
         for library in $(ldd "$client" | awk '/=> \// {print $3}'); do \
           case "$library" in \
             */libc.so.*|*/libm.so.*|*/libpthread.so.*|*/libresolv.so.*|*/librt.so.*|*/libdl.so.*) ;; \
             *) cp -L "$library" /opt/pg16/lib/ ;; \
           esac; \
         done; \
       done

FROM worker AS ops
COPY --from=postgres-clients /opt/pg16 /opt/pg16
COPY --chmod=755 deploy/pg_dump deploy/pg_restore /opt/pg16/
ENV PGDUMP_BIN=/opt/pg16/pg_dump PGRESTORE_BIN=/opt/pg16/pg_restore
