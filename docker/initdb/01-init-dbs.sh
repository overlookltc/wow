#!/usr/bin/env bash
set -euo pipefail

DB_USER="${POSTGRES_USER:-ai_novel}"
DEV_DB="${POSTGRES_DB:-ai_novel_en}"
TEST_DB="${POSTGRES_TEST_DB:-ai_novel_test}"

psql -v ON_ERROR_STOP=1 --username "$DB_USER" --dbname "$DEV_DB" <<-EOSQL
    CREATE EXTENSION IF NOT EXISTS vector;
EOSQL

if ! psql -tAc "SELECT 1 FROM pg_database WHERE datname = '${TEST_DB}'" --username "$DB_USER" --dbname postgres | grep -q 1; then
    psql -v ON_ERROR_STOP=1 --username "$DB_USER" --dbname postgres <<-EOSQL
        CREATE DATABASE "${TEST_DB}" OWNER "${DB_USER}";
EOSQL
fi

psql -v ON_ERROR_STOP=1 --username "$DB_USER" --dbname "$TEST_DB" <<-EOSQL
    CREATE EXTENSION IF NOT EXISTS vector;
EOSQL
