"""The Flask application: the JSON API plus the static frontend.

Every error comes back as JSON: {"error": "message"}.
  400 bad request  404 unknown engine/route or models not trained
  503 raw data missing  500 anything unexpected
"""
from __future__ import annotations

from flask import Flask, jsonify, send_from_directory
from werkzeug.exceptions import HTTPException

from backend.routes import api
from src.utils import paths
from src.utils.errors import (
    DatasetMissingError,
    NotTrainedError,
    UnknownEngineError,
    ValidationError,
)

_ERROR_STATUS = {
    ValidationError: 400,
    NotTrainedError: 404,
    UnknownEngineError: 404,
    DatasetMissingError: 503,
}


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False
    app.register_blueprint(api)
    _register_error_handlers(app)
    _register_frontend(app)
    return app


def _error(status: int, message: str):
    return jsonify({"error": message}), status


def _register_error_handlers(app: Flask) -> None:
    for exc_type, status in _ERROR_STATUS.items():
        app.register_error_handler(
            exc_type,
            lambda err, code=status: _error(code, str(err)),
        )

    @app.errorhandler(404)
    def not_found(_error):
        return _error(404, "unknown route")

    @app.errorhandler(405)
    def not_allowed(_error):
        return _error(405, "method not allowed for this route")

    @app.errorhandler(Exception)
    def unexpected(error: Exception):
        if isinstance(error, HTTPException):
            return _error(error.code or 500, error.description)
        app.logger.exception("unhandled error")
        return _error(500, "unexpected server error")


def _register_frontend(app: Flask) -> None:
    """Serve frontend/ as plain static files."""
    frontend = paths.frontend_dir()

    @app.get("/")
    def index():
        if (frontend / "index.html").is_file():
            return send_from_directory(frontend, "index.html")
        return jsonify({"service": "machina-api", "docs": "docs/API_DOCUMENTATION.md"})

    @app.get("/<path:filename>")
    def frontend_file(filename: str):
        if filename.startswith("api/") or not (frontend / filename).is_file():
            return _error(404, f"unknown route /{filename}")
        return send_from_directory(frontend, filename)
