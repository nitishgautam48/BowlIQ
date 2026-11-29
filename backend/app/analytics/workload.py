"""Bowling workload: balls per session, weekly totals and the 4-week trend.

  acute:chronic ratio (ACWR)  this week's balls ÷ the mean weekly balls of the last 4 weeks (this week included).
                              Above ACWR_HIGH (a sudden spike) or below ACWR_LOW after a solid base is flagged: in
                              cricket fast bowlers, spikes in workload are associated with injury risk
                              (Hulin et al. 2014, Br J Sports Med 48:708-712; Orchard et al. 2015).
  4-week trend                least-squares slope of the last 4 weekly totals (balls per week, per week).
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Optional

import numpy as np

from app.analytics.util import rnd

ACWR_HIGH = 1.5
ACWR_LOW = 0.8
WEEKS = 4


def week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


def analyse(sessions: list[dict], today: Optional[date] = None, weeks: int = 12) -> dict:
    """sessions: [{id, date (date), type, balls}] → per-session balls, weekly totals (oldest first, zero weeks
    included), ACWR and the 4-week trend."""
    today = today or date.today()
    this_week = week_start(today)
    totals: dict[date, int] = defaultdict(int)
    for s in sessions:
        totals[week_start(s["date"])] += int(s["balls"])
    weekly = []
    for i in range(weeks - 1, -1, -1):
        w = this_week - timedelta(weeks=i)
        weekly.append({"week_start": w.isoformat(), "balls": totals.get(w, 0)})
    last4 = [w["balls"] for w in weekly[-WEEKS:]]
    chronic = float(np.mean(last4)) if last4 else 0.0
    acute = weekly[-1]["balls"] if weekly else 0
    acwr = acute / chronic if chronic > 0 else None
    slope = float(np.polyfit(np.arange(len(last4)), last4, 1)[0]) if len(last4) >= 2 else None
    flags = []
    if acwr is not None and acwr > ACWR_HIGH:
        flags.append(f"This week's {acute} balls are {acwr:.1f}× your 4-week average: a spike linked to injury risk "
                     "in fast bowlers. Build up more gradually.")
    elif acwr is not None and acwr < ACWR_LOW and chronic >= 30:
        flags.append(f"This week's {acute} balls are well under your 4-week average ({chronic:.0f}): a sudden drop "
                     "can make the next spike harder on the body.")
    return {"sessions": [{"id": s["id"], "date": s["date"].isoformat(), "type": s.get("type"), "balls": int(s["balls"])}
                         for s in sorted(sessions, key=lambda s: s["date"])],
            "weekly": weekly, "this_week": acute, "chronic_4wk_mean": rnd(chronic, 1), "acwr": rnd(acwr, 2),
            "trend_balls_per_week": rnd(slope, 1), "flags": flags}
