import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.router import api_router
from app.core.config import settings
from app.core import tracing
from app.core.logging import setup_logging
from app.services.indexing_service import check_vector_db

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await check_vector_db()
    await asyncio.to_thread(tracing.check_connection)  # a network call: off the event loop
    yield
    await asyncio.to_thread(tracing.flush)  # send buffered traces before the process ends


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.include_router(api_router, prefix="/api/v1")
