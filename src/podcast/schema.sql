-- Spotify 播客分析与推荐系统 schema
-- 逻辑外键，不建物理 FK，导入按 shows -> episodes -> chart_entries 顺序保证一致性。

CREATE TABLE IF NOT EXISTS shows (
    show_uri       VARCHAR(64)  NOT NULL PRIMARY KEY,
    show_name      VARCHAR(512) NULL,
    publisher      VARCHAR(512) NULL,
    media_type     VARCHAR(32)  NULL,
    total_episodes DOUBLE       NULL,
    first_seen     DATE         NULL,
    last_seen      DATE         NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS episodes (
    episode_uri       VARCHAR(64)  NOT NULL PRIMARY KEY,
    show_uri          VARCHAR(64)  NOT NULL,
    episode_name      VARCHAR(1024) NULL,
    description_raw   MEDIUMTEXT   NULL,
    description_clean MEDIUMTEXT   NULL,
    languages_raw     VARCHAR(128) NULL,
    language_primary  VARCHAR(16)  NULL,
    is_english        TINYINT      NOT NULL DEFAULT 0,
    is_recommendable  TINYINT      NOT NULL DEFAULT 0,
    release_date      DATE         NULL,
    duration_ms       BIGINT       NULL,
    explicit          TINYINT      NULL,
    text_tokens       INT          NOT NULL DEFAULT 0,
    canonical_date    DATE         NULL,
    canonical_region  CHAR(2)      NULL,
    first_seen        DATE         NULL,
    last_seen         DATE         NULL,
    n_dates           INT          NOT NULL DEFAULT 0,
    n_regions         INT          NOT NULL DEFAULT 0,
    n_chart_rows      INT          NOT NULL DEFAULT 0,
    KEY idx_episodes_show (show_uri),
    KEY idx_episodes_lang (is_english, is_recommendable),
    KEY idx_episodes_canonical (canonical_date),
    KEY idx_episodes_rank (is_recommendable)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS chart_entries (
    id          BIGINT      NOT NULL AUTO_INCREMENT PRIMARY KEY,
    chart_date  DATE        NOT NULL,
    region      CHAR(2)     NOT NULL,
    `rank`      SMALLINT    NOT NULL,
    rank_move   VARCHAR(16) NULL,
    episode_uri VARCHAR(64) NOT NULL,
    show_uri    VARCHAR(64) NULL,
    duration_ms BIGINT      NULL,
    UNIQUE KEY uq_chart (chart_date, region, episode_uri),
    KEY idx_chart_date_region_rank (chart_date, region, `rank`),
    KEY idx_chart_episode (episode_uri),
    KEY idx_chart_show (show_uri)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS topic_terms (
    model    VARCHAR(8)   NOT NULL,
    k        SMALLINT     NOT NULL,
    topic_id SMALLINT     NOT NULL,
    `rank`   SMALLINT     NOT NULL,
    term     VARCHAR(64)  NOT NULL,
    weight   DOUBLE       NOT NULL,
    PRIMARY KEY (model, k, topic_id, `rank`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS episode_topics (
    model       VARCHAR(8)  NOT NULL,
    k           SMALLINT    NOT NULL,
    episode_uri VARCHAR(64) NOT NULL,
    topic_id    SMALLINT    NOT NULL,
    weight      DOUBLE      NOT NULL,
    PRIMARY KEY (model, k, episode_uri, topic_id),
    KEY idx_episode_topics_uri (episode_uri)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS eval_seeds (
    run_id          VARCHAR(32)  NOT NULL,
    seed_id         VARCHAR(8)   NOT NULL,
    episode_uri     VARCHAR(64)  NOT NULL,
    rank_tier       VARCHAR(16)  NULL,
    region          CHAR(2)      NULL,
    best_rank       SMALLINT     NULL,
    dominant_topic  INT          NULL,
    rationale       TEXT         NULL,
    PRIMARY KEY (run_id, seed_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS eval_pairs (
    run_id        VARCHAR(32)  NOT NULL,
    pair_id       VARCHAR(16)  NOT NULL,
    seed_id       VARCHAR(8)   NOT NULL,
    candidate_uri VARCHAR(64)  NOT NULL,
    scheme_mask   VARCHAR(8)   NULL,
    rel_student   TINYINT      NULL,
    rel_reviewer  TINYINT      NULL,
    note          TEXT         NULL,
    PRIMARY KEY (run_id, pair_id),
    KEY idx_eval_pairs_seed (run_id, seed_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS eval_metrics (
    run_id VARCHAR(32)  NOT NULL,
    scheme CHAR(1)      NOT NULL,
    metric VARCHAR(32)  NOT NULL,
    k      SMALLINT     NOT NULL,
    value  DOUBLE       NULL,
    PRIMARY KEY (run_id, scheme, metric, k)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ============================================================
-- 阶段 5：系统查询层汇总表（只追加，不改上面 8 张表）
-- 数据来源均为 artifacts 下已冻结的阶段 1/3/4 产物。
-- ============================================================

CREATE TABLE IF NOT EXISTS stage5_meta (
    meta_key   VARCHAR(64) NOT NULL PRIMARY KEY,
    meta_value TEXT        NULL,
    updated_at TIMESTAMP   NOT NULL DEFAULT CURRENT_TIMESTAMP
                            ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS market_overlap (
    region_a          CHAR(2) NOT NULL,
    region_b          CHAR(2) NOT NULL,
    n_dates           INT     NOT NULL,
    mean_intersection DOUBLE  NULL,
    mean_jaccard      DOUBLE  NULL,
    median_jaccard    DOUBLE  NULL,
    std_jaccard       DOUBLE  NULL,
    min_jaccard       DOUBLE  NULL,
    max_jaccard       DOUBLE  NULL,
    PRIMARY KEY (region_a, region_b)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS market_concentration (
    region            CHAR(2) NOT NULL PRIMARY KEY,
    n_dates           INT     NOT NULL,
    mean_hhi          DOUBLE  NULL,
    median_hhi        DOUBLE  NULL,
    min_hhi           DOUBLE  NULL,
    max_hhi           DOUBLE  NULL,
    mean_cr10         DOUBLE  NULL,
    mean_top1_share   DOUBLE  NULL,
    mean_n_shows      DOUBLE  NULL,
    full_window_hhi   DOUBLE  NULL,
    full_window_cr10  DOUBLE  NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS market_concentration_daily (
    chart_date  DATE    NOT NULL,
    region      CHAR(2) NOT NULL,
    hhi         DOUBLE  NULL,
    top1_share  DOUBLE  NULL,
    n_shows     INT     NULL,
    cr10        DOUBLE  NULL,
    PRIMARY KEY (chart_date, region),
    KEY idx_mcd_region_date (region, chart_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS market_top_shows (
    region      CHAR(2)     NOT NULL,
    show_uri    VARCHAR(64) NOT NULL,
    chart_rows  INT         NOT NULL,
    share_pct   DOUBLE      NULL,
    show_name   VARCHAR(512) NULL,
    PRIMARY KEY (region, show_uri),
    KEY idx_mts_region_rows (region, chart_rows)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS market_duration (
    region      CHAR(2) NOT NULL PRIMARY KEY,
    chart_rows  INT     NULL,
    valid_rows  INT     NULL,
    mean_min    DOUBLE  NULL,
    median_min  DOUBLE  NULL,
    p05_min     DOUBLE  NULL,
    p25_min     DOUBLE  NULL,
    p75_min     DOUBLE  NULL,
    p95_min     DOUBLE  NULL,
    p99_min     DOUBLE  NULL,
    max_min     DOUBLE  NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS duration_summary (
    scope      VARCHAR(32) NOT NULL PRIMARY KEY,
    n          INT     NULL,
    mean       DOUBLE  NULL,
    median     DOUBLE  NULL,
    p90        DOUBLE  NULL,
    p95        DOUBLE  NULL,
    p99        DOUBLE  NULL,
    max        DOUBLE  NULL,
    min        DOUBLE  NULL,
    mean_min   DOUBLE  NULL,
    median_min DOUBLE  NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS market_rank_move (
    region        CHAR(2) NOT NULL PRIMARY KEY,
    `DOWN`        INT NOT NULL DEFAULT 0,
    `NEW`         INT NOT NULL DEFAULT 0,
    `UNCHANGED`   INT NOT NULL DEFAULT 0,
    `UNKNOWN_GAP` INT NOT NULL DEFAULT 0,
    `UP`          INT NOT NULL DEFAULT 0
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS episode_history (
    episode_uri     VARCHAR(64) NOT NULL PRIMARY KEY,
    observable_days INT     NULL,
    max_run         INT     NULL,
    n_runs          INT     NULL,
    n_markets       TINYINT NULL,
    best_rank       SMALLINT NULL,
    mean_rank       DOUBLE  NULL,
    first_seen      DATE    NULL,
    last_seen       DATE    NULL,
    KEY idx_eh_best_rank (best_rank)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS episode_market_history (
    episode_uri     VARCHAR(64) NOT NULL,
    region          CHAR(2)     NOT NULL,
    observable_days INT     NULL,
    max_run         INT     NULL,
    n_runs          INT     NULL,
    best_rank       SMALLINT NULL,
    mean_rank       DOUBLE  NULL,
    first_seen      DATE    NULL,
    last_seen       DATE    NULL,
    PRIMARY KEY (episode_uri, region),
    KEY idx_emh_region_best (region, best_rank)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS topic_summary (
    model         VARCHAR(8) NOT NULL,
    k             SMALLINT   NOT NULL,
    topic_id      SMALLINT   NOT NULL,
    doc_share     DOUBLE     NULL,
    mean_weight   DOUBLE     NULL,
    top_terms     VARCHAR(512) NULL,
    top_episode_1 VARCHAR(1024) NULL,
    top_episode_2 VARCHAR(1024) NULL,
    top_episode_3 VARCHAR(1024) NULL,
    PRIMARY KEY (model, k, topic_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS topic_representatives (
    model        VARCHAR(8)  NOT NULL,
    k            SMALLINT    NOT NULL,
    topic_id     SMALLINT    NOT NULL,
    `rank`       TINYINT     NOT NULL,
    doc_id       INT         NOT NULL,
    episode_uri  VARCHAR(64) NOT NULL,
    episode_name VARCHAR(1024) NULL,
    show_name    VARCHAR(512)  NULL,
    weight       DOUBLE      NULL,
    PRIMARY KEY (model, k, topic_id, `rank`),
    KEY idx_topic_rep_uri (episode_uri)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS recommendation_items (
    run_id        VARCHAR(32) NOT NULL,
    scheme        CHAR(1)     NOT NULL,
    seed_id       VARCHAR(8)  NOT NULL,
    `rank`        SMALLINT    NOT NULL,
    candidate_uri VARCHAR(64) NOT NULL,
    score         DOUBLE      NULL,
    PRIMARY KEY (run_id, scheme, seed_id, `rank`),
    KEY idx_rec_seed_order (run_id, seed_id, scheme, `rank`),
    KEY idx_rec_candidate (candidate_uri)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id               VARCHAR(32) NOT NULL PRIMARY KEY,
    created_at           DATETIME    NULL,
    random_state         INT         NULL,
    n_pool               INT         NULL,
    n_seeds              INT         NULL,
    n_pairs              INT         NULL,
    primary_source       VARCHAR(64) NULL,
    reviewer_source      VARCHAR(64) NULL,
    source_manifest_json MEDIUMTEXT  NULL,
    loaded_at            TIMESTAMP   NOT NULL DEFAULT CURRENT_TIMESTAMP
                                     ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS eval_per_seed (
    run_id    VARCHAR(32) NOT NULL,
    scheme    CHAR(1)     NOT NULL,
    seed_id   VARCHAR(8)  NOT NULL,
    n_scored  TINYINT     NULL,
    p10       DOUBLE      NULL,
    ndcg      DOUBLE      NULL,
    diversity DOUBLE      NULL,
    rel_0     TINYINT     NULL,
    rel_1     TINYINT     NULL,
    rel_2     TINYINT     NULL,
    PRIMARY KEY (run_id, scheme, seed_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS eval_agreement (
    run_id     VARCHAR(32) NOT NULL PRIMARY KEY,
    n_overlap  INT         NULL,
    exact_rate DOUBLE      NULL,
    kappa      DOUBLE      NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS eval_stability (
    run_id   VARCHAR(32) NOT NULL,
    round_id VARCHAR(8)  NOT NULL,
    scheme   CHAR(1)     NOT NULL,
    p10      DOUBLE      NULL,
    ndcg     DOUBLE      NULL,
    rel_0    INT         NULL,
    rel_1    INT         NULL,
    rel_2    INT         NULL,
    PRIMARY KEY (run_id, round_id, scheme)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS eval_metrics_reviewer (
    run_id VARCHAR(32) NOT NULL,
    scheme CHAR(1)     NOT NULL,
    metric VARCHAR(32) NOT NULL,
    k      SMALLINT    NOT NULL,
    value  DOUBLE      NULL,
    PRIMARY KEY (run_id, scheme, metric, k)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
