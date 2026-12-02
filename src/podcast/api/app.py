"""阶段 5 Flask API：薄路由层，复用 queries。"""

from __future__ import annotations

import os

from flask import Flask, Blueprint, current_app, g, jsonify

import pymysql

from ..db import connect as default_connect
from . import queries
from .queries import QueryParamError
from .similarity import SimilarityService, SimilarityUnavailable, get_default_service


api_bp = Blueprint("api", __name__, url_prefix="/api")


def _ok(data):
    return jsonify({"ok": True, "data": data})


def _error(code: str, message: str, status: int):
    return jsonify({"ok": False, "error": {"code": code, "message": message}}), status


def _conn():
    if "conn" not in g:
        g.conn = current_app.config["DB_CONNECT"]()
    return g.conn


def _not_found(message: str = "资源不存在"):
    return _error("not_found", message, 404)


@api_bp.get("/health")
def health():
    return _ok(queries.get_health(_conn()))


@api_bp.get("/overview")
def overview():
    return _ok(queries.get_overview(_conn()))


@api_bp.get("/charts/filters")
def chart_filters():
    return _ok(queries.get_chart_filters(_conn()))


@api_bp.get("/charts")
def charts():
    from flask import request

    data = queries.get_chart_ranking(
        _conn(),
        request.args.get("date"),
        request.args.get("market"),
        request.args.get("page", 1),
        request.args.get("page_size", 25),
    )
    return _ok(data)


@api_bp.get("/markets")
def markets():
    return _ok(queries.get_market_overview(_conn()))


@api_bp.get("/markets/<region>")
def market_detail(region: str):
    from flask import request

    data = queries.get_market_detail(_conn(), region, request.args.get("limit", 20))
    if data is None:
        return _not_found(f"未找到市场：{region}")
    return _ok(data)


@api_bp.get("/episodes/<episode_uri>")
def episode_detail(episode_uri: str):
    data = queries.get_episode_detail(_conn(), episode_uri)
    if data is None:
        return _not_found(f"未找到单集：{episode_uri}")
    return _ok(data)


@api_bp.get("/topics")
def topics():
    from flask import request

    return _ok(queries.get_topics(_conn(), request.args.get("model")))


@api_bp.get("/topics/<model>/<int:topic_id>")
def topic_detail(model: str, topic_id: int):
    data = queries.get_topic_detail(_conn(), model, topic_id)
    if data is None:
        return _not_found(f"未找到主题：{model}/{topic_id}")
    return _ok(data)


@api_bp.get("/seeds")
def seeds():
    from flask import request

    return _ok(queries.get_seeds(_conn(), request.args.get("run_id")))


@api_bp.get("/recommend")
def recommend():
    from flask import request

    data = queries.get_recommendations(
        _conn(),
        request.args.get("seed_id"),
        request.args.get("scheme"),
        request.args.get("run_id"),
    )
    if data is None:
        return _not_found("未找到该冻结种子")
    return _ok(data)


@api_bp.get("/similar")
def similar():
    from flask import request

    data = queries.get_similar_episodes(
        _conn(),
        request.args.get("episode_uri"),
        request.args.get("scheme"),
        request.args.get("top_k", 10),
        service=current_app.config.get("SIMILARITY_SERVICE"),
        run_id=request.args.get("run_id"),
    )
    if data is None:
        return _not_found(f"未找到单集：{request.args.get('episode_uri')}")
    return _ok(data)


@api_bp.get("/evaluation")
def evaluation():
    from flask import request

    return _ok(queries.get_evaluation(_conn(), request.args.get("run_id")))


def create_app(
    connect_fn=None,
    similarity_service=None,
    artifacts_dir=None,
) -> Flask:
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.config["DB_CONNECT"] = connect_fn or default_connect
    app.config["FRONTEND_URL"] = os.getenv("FRONTEND_URL", "http://127.0.0.1:5173")
    if similarity_service is None:
        similarity_service = (
            SimilarityService(artifacts_dir=artifacts_dir)
            if artifacts_dir is not None
            else get_default_service()
        )
    app.config["SIMILARITY_SERVICE"] = similarity_service
    app.register_blueprint(api_bp)

    @app.get("/")
    def api_index():
        frontend = current_app.config["FRONTEND_URL"]
        return _ok(
            {
                "service": "Spotify 播客分析与推荐系统 API",
                "message": (
                    "这是 JSON API 服务，不是网页。网页入口请访问 "
                    f"{frontend}；API 健康检查为 /api/health。"
                ),
                "frontend": frontend,
                "api_base": "/api",
                "health": "/api/health",
                "endpoints": [
                    "/api/overview",
                    "/api/charts/filters",
                    "/api/charts?date=2026-07-27&market=us",
                    "/api/markets",
                    "/api/markets/us",
                    "/api/episodes/<episode_uri>",
                    "/api/topics",
                    "/api/topics/lda/0",
                    "/api/seeds",
                    "/api/similar?episode_uri=<episode_uri>&scheme=A&top_k=10",
                    "/api/recommend?seed_id=S01",
                    "/api/evaluation",
                ],
            }
        )

    @app.teardown_appcontext
    def close_db(exc):
        conn = g.pop("conn", None)
        if conn is not None:
            conn.close()

    @app.errorhandler(QueryParamError)
    def handle_param_error(exc):
        return _error("bad_request", str(exc), 400)

    @app.errorhandler(SimilarityUnavailable)
    def handle_similarity_unavailable(exc):
        return _error("similarity_unavailable", f"相似推荐服务不可用：{exc}", 503)

    @app.errorhandler(pymysql.MySQLError)
    def handle_db_error(exc):
        return _error("db_unavailable", f"数据库不可用：{exc}", 503)

    @app.errorhandler(404)
    def handle_404(exc):
        frontend = current_app.config["FRONTEND_URL"]
        return _error(
            "not_found",
            f"接口不存在。API 根路径没有网页；网页入口 {frontend}，健康检查 /api/health。",
            404,
        )

    @app.errorhandler(405)
    def handle_405(exc):
        return _error("method_not_allowed", "请求方法不支持", 405)

    @app.errorhandler(Exception)
    def handle_unexpected(exc):
        return _error("internal_error", f"服务器内部错误：{exc}", 500)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
