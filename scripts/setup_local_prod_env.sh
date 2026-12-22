#!/bin/bash
set -e

# =============================================================================
# Set up a local pre-production environment (PostgreSQL 16 + pgvector, stateless app)
# Creates the log directory, copies credentials from .env, and explains the Alembic migration
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$PROJECT_ROOT/.env.prod.local"
DEV_ENV="$PROJECT_ROOT/.env"
LOGS_DIR="$PROJECT_ROOT/logs"

load_env_var() {
    local key="$1"
    grep "^${key}=" "$DEV_ENV" 2>/dev/null | head -1 | cut -d= -f2-
}

# Read a URL from .env and print a KEY='...' line. The single quotes keep the shell from
# interpreting characters such as & ? $ when the file is sourced.
url_line() {
    local key="$1" default="$2" url
    url="$(load_env_var "$key")"
    case "$url" in
        # A comment may follow the closing quote. Without quotes, whitespace plus # also ends the
        # value, as in python-dotenv.
        \"*) url="${url#\"}"; url="${url%%\"*}" ;;
        \'*) url="${url#\'}"; url="${url%%\'*}" ;;
        *) url="$(printf '%s' "$url" | sed -E 's/(^|[[:space:]]+)#.*$//; s/[[:space:]]+$//')" ;;
    esac
    url="${url:-$default}"
    printf "%s='%s'\n" "$key" "$(printf '%s' "$url" | sed "s/'/'\\\\''/g")"
}

database_url_line() {
    url_line "DATABASE_URL" "postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_en"
}

echo "=== AI Novel DeepAgents - local pre-production setup ==="
echo "Project root: $PROJECT_ROOT"

# 1. Create the log directory
if [ -d "$LOGS_DIR" ]; then
    echo "[SKIP] logs/ already exists"
else
    mkdir -p "$LOGS_DIR"
    echo "[OK] Created logs/"
fi

# 2. Create .env.prod.local with the credentials from .env
# Any non-empty key counts as configured: not every provider's keys start with sk-.
if [ -f "$ENV_FILE" ] && grep -qE "^(export[[:space:]]+)?DEEPSEEK_API_KEY=[\"']?[^\"'[:space:]#]" "$ENV_FILE"; then
    chmod 600 "$ENV_FILE"
    echo "[SKIP] .env.prod.local already exists and has an API key"
    if ! grep -qE '^(export[[:space:]]+)?DATABASE_URL=.' "$ENV_FILE"; then
        # Files from the SQLite version have no DATABASE_URL. The leading newline covers a
        # file that does not end with one.
        { echo ""; database_url_line; } >> "$ENV_FILE"
        echo "[OK] Added DATABASE_URL to .env.prod.local"
    fi
    if ! grep -qE '^(export[[:space:]]+)?DEEPSEEK_BASE_URL=' "$ENV_FILE"; then
        # Without this line the CLI falls back to the address in .env, which could send this
        # key to another provider.
        PROD_MODEL="$(grep -E '^(export[[:space:]]+)?DEEPSEEK_MODEL=' "$ENV_FILE" | tail -1 | cut -d= -f2- | sed 's/#.*//' | tr -d "\"' ")"
        case "$PROD_MODEL" in
            */*) OFFICIAL="" ;;  # e.g. deepseek/deepseek-chat, an aggregator
            ""|deepseek*) OFFICIAL="yes" ;;
            *) OFFICIAL="" ;;
        esac
        if [ -n "$OFFICIAL" ]; then
            printf "\nDEEPSEEK_BASE_URL=''\n" >> "$ENV_FILE"
            # Same for the model: without this line the one in .env is used.
            if ! grep -qE '^(export[[:space:]]+)?DEEPSEEK_MODEL=' "$ENV_FILE"; then
                echo "DEEPSEEK_MODEL=deepseek-flash" >> "$ENV_FILE"
            fi
            echo "[OK] Added an empty DEEPSEEK_BASE_URL to .env.prod.local (the official DeepSeek address)"
        else
            echo "[WARN] .env.prod.local has no DEEPSEEK_BASE_URL and its model is not an official DeepSeek one; add the provider's address"
        fi
    fi
else
    EXISTING_KEY=""
    EXISTING_MODEL=""
    BASE_URL_LINE="$(url_line "DEEPSEEK_BASE_URL" "")"

    if [ -f "$DEV_ENV" ]; then
        EXISTING_KEY="$(load_env_var "DEEPSEEK_API_KEY")"
        EXISTING_MODEL="$(load_env_var "DEEPSEEK_MODEL")"
        # Fill in a default model only for the official DeepSeek address. Other providers need
        # the model named in .env.
        if [ -z "$EXISTING_MODEL" ] && [ "$BASE_URL_LINE" != "DEEPSEEK_BASE_URL=''" ]; then
            echo "[WARN] .env sets DEEPSEEK_BASE_URL but not DEEPSEEK_MODEL; add the model name to .env.prod.local"
        fi
        [ -n "$EXISTING_KEY" ] && echo "[OK] Copied DEEPSEEK_API_KEY from .env"
        [ -n "$(load_env_var "DATABASE_URL")" ] && echo "[OK] Copied DATABASE_URL from .env"
    fi

    if [ "$BASE_URL_LINE" = "DEEPSEEK_BASE_URL=''" ]; then
        EXISTING_MODEL="${EXISTING_MODEL:-deepseek-flash}"
    fi

    # umask 077 makes a newly created file 600 from the start. For an existing
    # file, tighten permissions before writing so contents are never exposed.
    (
        umask 077
        if [ -e "$ENV_FILE" ]; then
            chmod 600 "$ENV_FILE"
        fi
        cat > "$ENV_FILE" << EOF
# =============================================================================
# Local pre-production settings (PostgreSQL 16 + pgvector, stateless app)
# Logs and ports are separate from development
# setup_local_prod_env.sh copied the credentials from .env
# =============================================================================

# LLM
DEEPSEEK_API_KEY=${EXISTING_KEY}
DEEPSEEK_MODEL=${EXISTING_MODEL}
${BASE_URL_LINE}
DEEPSEEK_MAX_TOKENS=$(load_env_var "DEEPSEEK_MAX_TOKENS")

# Database (PostgreSQL 16 + pgvector)
$(database_url_line)
DB_POOL_MIN_SIZE=2
DB_POOL_MAX_SIZE=20
EOF
    )
    chmod 600 "$ENV_FILE"

    if [ -n "$EXISTING_KEY" ]; then
        echo "[OK] Created .env.prod.local (API key copied)"
    else
        echo "[OK] Created .env.prod.local (fill in DEEPSEEK_API_KEY yourself)"
    fi
fi

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo ""
echo "1. Start PostgreSQL 16 + pgvector and run the Alembic migrations:"
echo "   docker compose up -d"
echo "   set -a && source .env.prod.local && set +a"
echo "   .venv/bin/alembic upgrade head"
echo ""
echo "2. Start the API (on its own port, 8001):"
echo "   uvicorn ai_novel.api.server:app --app-dir src --host 127.0.0.1 --port 8001 --log-level info 2>&1 | tee logs/api.log"
echo ""
echo "3. Run the smoke test:"
echo "   BASE_URL=http://127.0.0.1:8001 PROJECT_ID=<id> bash scripts/run_local_prod_smoke.sh"
echo ""
echo "4. Fallback warnings from chapter generation appear in the CLI output (the HTTP API does not generate chapters)."
