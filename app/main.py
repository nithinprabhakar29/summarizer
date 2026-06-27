from fastapi import FastAPI

from app.api.endpoints import router
from app.core.config import APP_TITLE, APP_VERSION
from app.services import jobs

app = FastAPI(title=APP_TITLE, version=APP_VERSION)
app.include_router(router)


@app.on_event("startup")
def on_startup() -> None:
    jobs.init_db()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
