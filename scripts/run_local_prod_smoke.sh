#!/bin/bash
set -e

# =============================================================================
# Smoke test for a local production setup
# Start the API before running this
# Usage: BASE_URL=http://127.0.0.1:8001 PROJECT_ID=<id> bash scripts/run_local_prod_smoke.sh
# =============================================================================

BASE_URL="${BASE_URL:-http://127.0.0.1:8001}"
PROJECT_ID="${PROJECT_ID:-}"
USER_ID=""  # assigned by POST /api/users below
PASS=0
FAIL=0

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

check() {
    local label="$1"; shift
    if "$@" > /dev/null 2>&1; then
        echo -e "${GREEN}[PASS]${NC} $label"
        PASS=$((PASS + 1))
    else
        echo -e "${RED}[FAIL]${NC} $label"
        FAIL=$((FAIL + 1))
    fi
}

check_status() {
    local label="$1"; shift
    local expected="$1"; shift
    local actual
    actual=$("$@" 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('code','?'))" 2>/dev/null || echo "error")
    if [ "$actual" = "$expected" ]; then
        echo -e "${GREEN}[PASS]${NC} $label"
        PASS=$((PASS + 1))
    else
        echo -e "${RED}[FAIL]${NC} $label (expected code=$expected, got=$actual)"
        FAIL=$((FAIL + 1))
    fi
}

echo "=== AI Novel DeepAgents - local production smoke test ==="
echo "BASE_URL: $BASE_URL"
echo "PROJECT_ID: ${PROJECT_ID:-(not set; skipping the project checks)}"
echo ""

# ---- Infrastructure ----
check "health" curl -sf "$BASE_URL/health"

# ---- Users ----
USER_JSON=$(curl -sf -X POST "$BASE_URL/api/users" -H "Content-Type: application/json" -d '{}' || echo "{}")
USER_ID=$(printf '%s' "$USER_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['data']['user_id'])" 2>/dev/null || echo "missing_user")
USER_TOKEN=$(printf '%s' "$USER_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['data']['api_token'])" 2>/dev/null || echo "")
if [ "$USER_ID" != "missing_user" ] && [ -n "$USER_TOKEN" ]; then
    echo -e "${GREEN}[PASS]${NC} create user (POST /api/users)"
    PASS=$((PASS + 1))
else
    echo -e "${RED}[FAIL]${NC} create user (POST /api/users)"
    FAIL=$((FAIL + 1))
fi
echo "USER_ID: $USER_ID"
check_status "get user (GET /api/users/$USER_ID)" 0 curl -sf "$BASE_URL/api/users/$USER_ID"

# ---- Checks that need PROJECT_ID ----
if [ -n "$PROJECT_ID" ]; then
    PROJECT_ID_ENCODED=$(python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$PROJECT_ID")
    PROFILE="$BASE_URL/api/novels/$PROJECT_ID_ENCODED/profile"
    CHAPTERS="$BASE_URL/api/novels/$PROJECT_ID_ENCODED/chapters"
    LATEST="$BASE_URL/api/novels/$PROJECT_ID_ENCODED/chapters/latest"
    CHOICE="$BASE_URL/api/novels/$PROJECT_ID_ENCODED/choices/current"
    POLL="$BASE_URL/api/novels/$PROJECT_ID_ENCODED/polls/current"
    PROGRESS="$BASE_URL/api/users/$USER_ID/progress/$PROJECT_ID_ENCODED"
    PROGRESS_PAYLOAD=$(python3 -c 'import json, sys; print(json.dumps({"project_id": sys.argv[1], "chapter_seq": 1, "chapter_title": "Test chapter", "percent": 50}, ensure_ascii=False))' "$PROJECT_ID")

    check_status "novel profile" 0 curl -sf "$PROFILE"
    check_status "chapters list" 0 curl -sf "$CHAPTERS"
    check_status "latest chapter" 0 curl -sf "$LATEST"
    check_status "current choice" 0 curl -sf "$CHOICE"
    check_status "current poll" 0 curl -sf "$POLL"
    check_status "user progress (GET)" 0 curl -sf "$PROGRESS" -H "X-User-Token: $USER_TOKEN"

    # Write reading progress
    check_status "update progress (POST)" 0 curl -sf -X POST "$BASE_URL/api/users/$USER_ID/progress" \
        -H "Content-Type: application/json" \
        -H "X-User-Token: $USER_TOKEN" \
        -d "$PROGRESS_PAYLOAD"

    # Read it back
    check_status "read progress after write" 0 curl -sf "$PROGRESS" -H "X-User-Token: $USER_TOKEN"

    # Interaction history
    check_status "user interactions" 0 curl -sf "$BASE_URL/api/users/$USER_ID/interactions" -H "X-User-Token: $USER_TOKEN"
fi

echo ""
echo "=== Result: $PASS passed, $FAIL failed ==="

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
exit 0
