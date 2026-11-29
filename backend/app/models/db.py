"""SQLModel tables, engine and versioned schema migrations (SQLite, PRAGMA user_version)."""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Column, DateTime, UniqueConstraint, event, text
from sqlmodel import Field, Session, SQLModel, create_engine

from app.core.config import settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(d: Optional[datetime]) -> Optional[str]:
    """ISO-8601 with an explicit UTC offset, whether SQLite hands back an aware or a naive datetime."""
    if d is None:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc).isoformat(timespec="seconds")


def _ts() -> Column:
    return Column(DateTime(timezone=True), nullable=False, default=utcnow)


class Job(SQLModel, table=True):
    id: str = Field(primary_key=True)
    owner_id: str = Field(default="owner", index=True)
    status: str = Field(default="queued", index=True)
    stage: str = "Queued"
    progress: int = 0
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    error_fix: Optional[str] = None
    params_json: str = "{}"
    worker: Optional[str] = None
    lease_until: Optional[datetime] = Field(default=None, sa_column=Column(DateTime(timezone=True), nullable=True))
    created_at: datetime = Field(default_factory=utcnow, sa_column=_ts())
    updated_at: datetime = Field(default_factory=utcnow, sa_column=_ts())


class Analysis(SQLModel, table=True):
    id: str = Field(primary_key=True)
    owner_id: str = Field(default="owner", index=True)
    bowler_name: str = Field(index=True)
    created_at: datetime = Field(default_factory=utcnow, sa_column=_ts())
    ball_speed_kmh: Optional[float] = None
    quality: str = "Low"
    top_finding: Optional[str] = None
    has_front: bool = False
    metrics_json: str = "{}"
    result_json: str = "{}"


class Feedback(SQLModel, table=True):
    __table_args__ = (UniqueConstraint("analysis_id", "finding_rank", name="uq_feedback_rank"),)
    id: Optional[int] = Field(default=None, primary_key=True)
    analysis_id: str = Field(foreign_key="analysis.id", index=True, ondelete="CASCADE")
    finding_rank: int
    helpful: bool
    created_at: datetime = Field(default_factory=utcnow, sa_column=_ts())


class Profile(SQLModel, table=True):
    """One bowler profile per account (owner)."""
    owner_id: str = Field(primary_key=True)
    name: str = "Me"
    height_cm: Optional[float] = None
    bowling_arm: Optional[str] = None  # right | left
    bowling_type: Optional[str] = None  # fast | fast-medium | medium | spin
    level: Optional[str] = None  # junior | club | academy | first-class | international
    goal: Optional[str] = None
    updated_at: datetime = Field(default_factory=utcnow, sa_column=_ts())


class TrainingSession(SQLModel, table=True):
    __tablename__ = "training_session"
    id: str = Field(primary_key=True)
    owner_id: str = Field(default="owner", index=True)
    date: str = Field(index=True)  # YYYY-MM-DD
    type: str = "nets"  # nets | match
    notes: Optional[str] = None
    status: str = "empty"  # empty | processing | ready | failed
    job_id: Optional[str] = None
    source_name: Optional[str] = None
    source_duration_s: Optional[float] = None
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=utcnow, sa_column=_ts())
    updated_at: datetime = Field(default_factory=utcnow, sa_column=_ts())


class Delivery(SQLModel, table=True):
    """One ball of a session. Its analysis (clip, keypoints, 3D, metrics, events, ball speed) is an ordinary Analysis
    row + storage folder, so every /analysis/{id} endpoint works on it."""
    id: str = Field(primary_key=True)
    session_id: str = Field(foreign_key="training_session.id", index=True, ondelete="CASCADE")
    owner_id: str = Field(default="owner", index=True)
    number: int = 0  # ball number in the session (1-based, in time order)
    start_s: float = 0.0  # clip span in the session video
    end_s: float = 0.0
    release_s: Optional[float] = None  # segmentation's estimate
    detect_confidence: Optional[str] = None
    detect_reason: Optional[str] = None
    status: str = "pending"  # pending | analysing | done | failed
    progress: int = 0
    stage: Optional[str] = None
    analysis_id: Optional[str] = Field(default=None, index=True)
    ball_speed_kmh: Optional[float] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    analytics_json: str = "{}"
    created_at: datetime = Field(default_factory=utcnow, sa_column=_ts())


class TrainingPlan(SQLModel, table=True):
    """A 2-week plan generated from a session's top fixes (drills from coaching_notes.md)."""
    __tablename__ = "training_plan"
    id: str = Field(primary_key=True)
    owner_id: str = Field(default="owner", index=True)
    source_session_id: str
    start_date: str  # YYYY-MM-DD
    status: str = "active"  # active | archived
    fixes_json: str = "[]"  # [{metric, title, unit, baseline, target_text}]
    days_json: str = "[]"  # [{day, date, kind, items: [{id, kind, text, metric}]}]
    done_json: str = "[]"  # ids of checked items
    created_at: datetime = Field(default_factory=utcnow, sa_column=_ts())


class ShareLink(SQLModel, table=True):
    """Read-only link to a session or a delivery."""
    __tablename__ = "share_link"
    token: str = Field(primary_key=True)
    owner_id: str = Field(index=True)
    kind: str  # session | delivery
    target_id: str
    revoked: bool = False
    views: int = 0
    created_at: datetime = Field(default_factory=utcnow, sa_column=_ts())


# Each entry upgrades the schema by one version. Version 1 = the original (pre-audit) schema created by create_all.
MIGRATIONS: list[list[str]] = [
    # v2: ownership, job leases, FK + cascade + unique feedback, composite index
    [
        "ALTER TABLE job ADD COLUMN owner_id VARCHAR NOT NULL DEFAULT 'owner'",
        "ALTER TABLE job ADD COLUMN worker VARCHAR",
        "ALTER TABLE job ADD COLUMN lease_until DATETIME",
        "ALTER TABLE analysis ADD COLUMN owner_id VARCHAR NOT NULL DEFAULT 'owner'",
        "CREATE TABLE feedback_new (id INTEGER PRIMARY KEY, analysis_id VARCHAR NOT NULL "
        "REFERENCES analysis(id) ON DELETE CASCADE, finding_rank INTEGER NOT NULL, helpful BOOLEAN NOT NULL, "
        "created_at DATETIME NOT NULL, CONSTRAINT uq_feedback_rank UNIQUE (analysis_id, finding_rank))",
        "INSERT OR REPLACE INTO feedback_new (analysis_id, finding_rank, helpful, created_at) "
        "SELECT analysis_id, finding_rank, helpful, created_at FROM feedback "
        "WHERE analysis_id IN (SELECT id FROM analysis) ORDER BY created_at",
        "DROP TABLE feedback",
        "ALTER TABLE feedback_new RENAME TO feedback",
    ],
    # v3: profile, training sessions and their deliveries
    [
        "CREATE TABLE IF NOT EXISTS profile (owner_id VARCHAR NOT NULL PRIMARY KEY, name VARCHAR NOT NULL, "
        "height_cm FLOAT, bowling_arm VARCHAR, bowling_type VARCHAR, level VARCHAR, goal VARCHAR, "
        "updated_at DATETIME NOT NULL)",
        "CREATE TABLE IF NOT EXISTS training_session (id VARCHAR NOT NULL PRIMARY KEY, owner_id VARCHAR NOT NULL, "
        "date VARCHAR NOT NULL, type VARCHAR NOT NULL, notes VARCHAR, status VARCHAR NOT NULL, job_id VARCHAR, "
        "source_name VARCHAR, source_duration_s FLOAT, error_message VARCHAR, created_at DATETIME NOT NULL, "
        "updated_at DATETIME NOT NULL)",
        "CREATE TABLE IF NOT EXISTS delivery (id VARCHAR NOT NULL PRIMARY KEY, session_id VARCHAR NOT NULL "
        "REFERENCES training_session(id) ON DELETE CASCADE, owner_id VARCHAR NOT NULL, number INTEGER NOT NULL, "
        "start_s FLOAT NOT NULL, end_s FLOAT NOT NULL, release_s FLOAT, detect_confidence VARCHAR, "
        "detect_reason VARCHAR, status VARCHAR NOT NULL, progress INTEGER NOT NULL, stage VARCHAR, analysis_id VARCHAR, "
        "ball_speed_kmh FLOAT, error_code VARCHAR, error_message VARCHAR, analytics_json VARCHAR NOT NULL, "
        "created_at DATETIME NOT NULL)",
    ],
    # v4: training plans and share links
    [
        "CREATE TABLE IF NOT EXISTS training_plan (id VARCHAR NOT NULL PRIMARY KEY, owner_id VARCHAR NOT NULL, "
        "source_session_id VARCHAR NOT NULL, start_date VARCHAR NOT NULL, status VARCHAR NOT NULL, "
        "fixes_json VARCHAR NOT NULL, days_json VARCHAR NOT NULL, done_json VARCHAR NOT NULL, created_at DATETIME NOT NULL)",
        "CREATE TABLE IF NOT EXISTS share_link (token VARCHAR NOT NULL PRIMARY KEY, owner_id VARCHAR NOT NULL, "
        "kind VARCHAR NOT NULL, target_id VARCHAR NOT NULL, revoked BOOLEAN NOT NULL, views INTEGER NOT NULL, "
        "created_at DATETIME NOT NULL)",
    ],
]
INDEXES = [
    "CREATE INDEX IF NOT EXISTS ix_feedback_analysis_id ON feedback (analysis_id)",
    "CREATE INDEX IF NOT EXISTS ix_job_owner_id ON job (owner_id)",
    "CREATE INDEX IF NOT EXISTS ix_job_status ON job (status)",
    "CREATE INDEX IF NOT EXISTS ix_analysis_owner_id ON analysis (owner_id)",
    "CREATE INDEX IF NOT EXISTS ix_analysis_owner_bowler_created ON analysis (owner_id, bowler_name, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_training_session_owner_id ON training_session (owner_id)",
    "CREATE INDEX IF NOT EXISTS ix_training_session_date ON training_session (date)",
    "CREATE INDEX IF NOT EXISTS ix_delivery_session_id ON delivery (session_id)",
    "CREATE INDEX IF NOT EXISTS ix_delivery_owner_id ON delivery (owner_id)",
    "CREATE INDEX IF NOT EXISTS ix_delivery_analysis_id ON delivery (analysis_id)",
    "CREATE INDEX IF NOT EXISTS ix_training_plan_owner_id ON training_plan (owner_id)",
    "CREATE INDEX IF NOT EXISTS ix_share_link_owner_id ON share_link (owner_id)",
]
SCHEMA_VERSION = 1 + len(MIGRATIONS)

_engine = None
_engine_lock = threading.Lock()


def _migrate(engine) -> None:
    with engine.begin() as c:
        existing = {r[0] for r in c.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'")}
        version = c.exec_driver_sql("PRAGMA user_version").scalar() or 0
        if not existing:  # fresh database: create the current schema directly
            SQLModel.metadata.create_all(c)
            version = SCHEMA_VERSION
        elif version == 0:
            version = 1  # pre-migration database created by create_all
        c.exec_driver_sql("PRAGMA foreign_keys=OFF")
        for i in range(version - 1, len(MIGRATIONS)):
            for stmt in MIGRATIONS[i]:
                c.exec_driver_sql(stmt)
        for stmt in INDEXES:
            c.exec_driver_sql(stmt)
        c.exec_driver_sql(f"PRAGMA user_version={SCHEMA_VERSION}")
        c.exec_driver_sql("PRAGMA foreign_keys=ON")


def get_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                settings.storage_dir.mkdir(parents=True, exist_ok=True)
                eng = create_engine(f"sqlite:///{settings.db_path}", connect_args={"check_same_thread": False})

                @event.listens_for(eng, "connect")
                def _pragma(dbapi_conn, _):
                    cur = dbapi_conn.cursor()
                    cur.execute("PRAGMA journal_mode=WAL")
                    cur.execute("PRAGMA busy_timeout=5000")
                    cur.execute("PRAGMA foreign_keys=ON")
                    cur.close()

                _migrate(eng)
                _engine = eng
    return _engine


def session() -> Session:
    return Session(get_engine())


def db_ok() -> bool:
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
