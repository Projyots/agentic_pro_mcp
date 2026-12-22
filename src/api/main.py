"""
FastAPI application entry point.
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.config import get_settings
from src.mcp.server import mcp
from src.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("AgenticAI API starting up", extra={"env": get_settings().app_env})
    yield

    logger.info("AgenticAI API shutting down")


app = FastAPI(
    title="AgenticAI Pro",
    description="End-to-end Agentic AI with RAG on Azure",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    logger.info(
        f"{request.method} {request.url.path}",
        extra={"status": response.status_code, "ms": elapsed},
    )
    return response


# ── Global error handler ──────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", extra={"path": str(request.url.path)})
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again."},
    )


app.include_router(router, prefix="/api/v1")

# ── MCP server — mounted at /mcp ──────────────────────────────────────────────
# MCP clients connect via:
#   SSE transport (legacy):        GET  /mcp/sse
#   Streamable HTTP (recommended): POST /mcp/
try:
    app.mount("/mcp", mcp.http_app(transport="streamable-http"))
except AttributeError:
    # Fallback for older fastmcp versions without http_app
    logger.warning("FastMCP http_app not available — MCP mount skipped")
