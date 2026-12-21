#!/bin/bash
set -e

# =============================================================================
# 本地预生产环境初始化脚本（PostgreSQL 16 + pgvector 无状态架构）
# 创建日志目录 + 自动同步 .env 中的凭据 + 引导 Alembic 迁移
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

# 输出 DATABASE_URL=... 行。值用单引号包裹：连接串中的 & ? $ 等字符在 source 时会被 shell 解释。
database_url_line() {
    local url
    url="$(load_env_var "DATABASE_URL")"
    case "$url" in
        \"*\"|\'*\') url="${url:1:${#url}-2}" ;;
    esac
    url="${url:-postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel}"
    printf "DATABASE_URL='%s'\n" "$(printf '%s' "$url" | sed "s/'/'\\\\''/g")"
}

echo "=== AI Novel DeepAgents - 本地预生产环境初始化 ==="
echo "项目根目录: $PROJECT_ROOT"

# 1. 创建日志目录
if [ -d "$LOGS_DIR" ]; then
    echo "[SKIP] logs/ 已存在"
else
    mkdir -p "$LOGS_DIR"
    echo "[OK] 创建 logs/"
fi

# 2. 创建 .env.prod.local（自动同步 .env 中的凭据）
if [ -f "$ENV_FILE" ] && grep -q "DEEPSEEK_API_KEY=sk-" "$ENV_FILE" 2>/dev/null; then
    chmod 600 "$ENV_FILE"
    echo "[SKIP] .env.prod.local 已存在且包含 API Key"
    if ! grep -qE '^(export[[:space:]]+)?DATABASE_URL=.' "$ENV_FILE"; then
        # 旧版（SQLite 时期）生成的文件没有 DATABASE_URL；前置换行以防文件末尾缺少换行符。
        { echo ""; database_url_line; } >> "$ENV_FILE"
        echo "[OK] 向 .env.prod.local 补充 DATABASE_URL"
    fi
else
    EXISTING_KEY=""
    EXISTING_MODEL="deepseek-flash"

    if [ -f "$DEV_ENV" ]; then
        EXISTING_KEY="$(load_env_var "DEEPSEEK_API_KEY")"
        EXISTING_MODEL="$(load_env_var "DEEPSEEK_MODEL")"
        [ -n "$EXISTING_KEY" ] && echo "[OK] 从 .env 同步 DEEPSEEK_API_KEY"
        [ -n "$(load_env_var "DATABASE_URL")" ] && echo "[OK] 从 .env 同步 DATABASE_URL"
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
# 本地预生产环境变量（PostgreSQL 16 + pgvector 无状态部署）
# 日志与端口均与开发环境独立
# 凭据从 .env 自动同步（运行 setup_local_prod_env.sh 即可更新）
# =============================================================================

# LLM
DEEPSEEK_API_KEY=${EXISTING_KEY}
DEEPSEEK_MODEL=${EXISTING_MODEL:-deepseek-flash}

# Database (PostgreSQL 16 + pgvector)
$(database_url_line)
DB_POOL_MIN_SIZE=2
DB_POOL_MAX_SIZE=20
EOF
    )
    chmod 600 "$ENV_FILE"

    if [ -n "$EXISTING_KEY" ]; then
        echo "[OK] 创建 .env.prod.local（已自动配置 API Key）"
    else
        echo "[OK] 创建 .env.prod.local（请手动填写 DEEPSEEK_API_KEY）"
    fi
fi

echo ""
echo "=== 环境初始化完成 ==="
echo ""
echo "后续步骤："
echo ""
echo "1. 启动 PostgreSQL 16 + pgvector 并执行 Alembic 迁移："
echo "   docker compose up -d"
echo "   set -a && source .env.prod.local && set +a"
echo "   .venv/bin/alembic upgrade head"
echo ""
echo "2. 启动 API（独立端口 8001）："
echo "   uvicorn ai_novel.api.server:app --app-dir src --host 127.0.0.1 --port 8001 --log-level info 2>&1 | tee logs/api.log"
echo ""
echo "3. 运行 Shell 冒烟测试："
echo "   BASE_URL=http://127.0.0.1:8001 PROJECT_ID=<id> bash scripts/run_local_prod_smoke.sh"
echo ""
echo "4. 生成节点回退日志会出现在 CLI 输出中（HTTP API 服务不执行章节生成）。"
