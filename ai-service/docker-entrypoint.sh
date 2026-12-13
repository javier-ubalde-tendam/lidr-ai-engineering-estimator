#!/bin/sh
# Arranque del servicio IA: migra la base de datos y ejecuta el comando recibido (CMD o `run`).
# RUN_MIGRATIONS=false omite las migraciones (p. ej. réplicas adicionales o un job aparte).
set -e

if [ "${RUN_MIGRATIONS:-true}" != "false" ]; then
    alembic upgrade head
fi

exec "$@"
