from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ai_novel.api.routes import novels, chapters, choices, polls, users, stats

app = FastAPI(title="AI Novel API", version="1.0.0")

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
