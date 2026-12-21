import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ai_novel.api.routes import chapters, choices, novels, polls, stats, users
from ai_novel.db.pg_pool import PGPool


@asynccontextmanager
async def lifespan(_app: FastAPI):
    opened_here = False
    if not PGPool.is_configured() and os.environ.get("DATABASE_URL"):
        PGPool.configure()
        opened_here = True
    try:
        yield
    finally:
        if opened_here:
            PGPool.close()


app = FastAPI(title="AI Novel API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(novels.router)
app.include_router(chapters.router)
app.include_router(choices.router)
app.include_router(polls.router)
app.include_router(users.router)
app.include_router(stats.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
