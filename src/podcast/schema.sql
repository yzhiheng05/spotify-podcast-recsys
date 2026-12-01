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
