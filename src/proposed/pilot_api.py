"""Open-platform GLM client, prompt definitions and resumable request cache."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import random
import sqlite3
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

MODEL = "glm-5.3-flash"
ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
API_TIMEOUT_SECONDS = 180
OUTSIDE = ["work_study", "maintenance", "dining", "leisure", "escort", "other"]
ACT = ["home", *OUTSIDE]
TIMES = [*ACT, "travel"]
DEFINITIONS = (
    "home: all time in the person's own home, including any remote work; "
    "work_study: out-of-home paid work or education; maintenance: shopping, "
    "appointments and routine errands; dining: out-of-home eating; "
    "leisure: recreation or social visits; escort: drop-off/pick-up or accompanying; "
    "other: other out-of-home activities; travel: time physically traveling."
)
FORECAST = (
    "Simulate ONE plausible adult person-day in Puget Sound. Forecast participation "
    "and cumulative minutes, not sequences. Activity definitions: " + DEFINITIONS +
    " The supplied optional donor profile is soft evidence, the target attributes "
    "and weekday take precedence. Account for uncertain activity choices and permit "
    "a stay-at-home day. Return one JSON object exactly with keys "
    '"participation" (six integers 0/1 for ' + ", ".join(OUTSIDE) + ") and "
    '"away_minutes" (seven nonnegative integer minutes in the same order plus travel). '
    "Their sum must be less than 1440. The residual is assigned to home, which is "
    "always participated in. A positive activity duration requires participation 1. "
    "For instantaneous escort or other events, participation 1 with zero minutes is "
    "allowed. Output JSON only."
)
PROFILE = (
    "Summarize this person's recurring travel-related activity and daily time-use "
    "patterns from the short observed diary. " + DEFINITIONS +
    " Distinguish weekday versus weekend when supported, summarize frequencies, "
    "approximate durations and day-to-day variation. Express uncertainty for sparse "
    "evidence. Avoid extrapolating socioeconomic stereotypes, adding new facts, or "
    "restating age/income and other demographics. Return a JSON object with "
    'exactly three short English strings: "regular_patterns", "variability", "limits". '
    "Use at most 35 words for each value so a later simulator can consume it."
)
CRITIQUE = (
    "Compare this donor's simulated and observed person-days by participation and "
    "cumulative duration. Identify systematic mismatches and how to change the "
    "profile given very few observed days. Pay attention to weekday/weekend and "
    "do not treat all errors as stable preferences. " + DEFINITIONS +
    ' Return JSON with exactly one short English string under "feedback" (up to 90 words).'
)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def validate_forecast(value):
    if not isinstance(value, dict) or set(value) != {"participation", "away_minutes"}:
        raise ValueError("Unexpected forecast keys")
    p, t = value["participation"], value["away_minutes"]
    if isinstance(p, dict) and set(p) == set(OUTSIDE):
        p = [p[k] for k in OUTSIDE]
    if isinstance(t, dict) and set(t) == set([*OUTSIDE, "travel"]):
        t = [t[k] for k in [*OUTSIDE, "travel"]]
    if not isinstance(p, list) or len(p) != 6 or any(type(v) is not int or v not in (0, 1) for v in p):
        raise ValueError("Participation must have six binary integers")
    if not isinstance(t, list) or len(t) != 7 or any(type(v) is not int or v < 0 for v in t):
        raise ValueError("Away minutes must have seven nonnegative integers")
    if sum(t) >= 1440 or any(v and not d for d, v in zip(p, t)):
        raise ValueError("Away minutes violate the daily budget or participation")
    return {"participation": [1, *p], "minutes": [1440 - sum(t), *t]}


def validate_text(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError("Unexpected profile keys")
    if not all(isinstance(value[k], str) and 0 < len(value[k].strip()) <= 1100 for k in keys):
        raise ValueError("Profile values must be nonempty short strings")
    return {k: value[k].strip() for k in keys}


@dataclass(frozen=True)
class Job:
    name: str
    system: str
    user: dict
    kind: str
    max_tokens: int

    def payload(self, correction=""):
        return {
            "model": MODEL, "thinking": {"type": "enabled"},
            "reasoning_effort": "low", "temperature": 1, "top_p": 0.95,
            "max_tokens": self.max_tokens, "stream": False,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.system + correction},
                {"role": "user", "content": compact(self.user)},
            ],
        }

    @property
    def digest(self):
        return sha256(compact(self.payload()).encode("utf-8")).hexdigest()

    def validate(self, value):
        if self.kind == "forecast":
            return validate_forecast(value)
        keys = ("feedback",) if self.kind == "critique" else ("regular_patterns", "variability", "limits")
        return validate_text(value, keys)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class RequestFailure(RuntimeError):
    def __init__(self, message, attempts, limited=False):
        super().__init__(message)
        self.attempts = attempts
        self.limited = limited


class OnlineClient:
    def __init__(self, key):
        self.key = key
        self.local = threading.local()

    def execute(self, job):
        if not hasattr(self.local, "opener"):
            self.local.opener = build_opener(NoRedirect)
        attempts, correction, limited = [], "", False
        malformed_responses = 0
        for attempt in range(5):
            usage, status = {}, None
            retry_after = 0.0
            try:
                request = Request(
                    ENDPOINT, data=compact(job.payload(correction)).encode("utf-8"),
                    headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
                )
                with self.local.opener.open(request, timeout=API_TIMEOUT_SECONDS) as response:
                    status = response.status
                    data = json.load(response)
                usage = data.get("usage") or {}
                if data.get("model", "").casefold() != MODEL:
                    raise RequestFailure("The API returned a different model", attempts)
                choice = data["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise ValueError("Model response did not finish normally")
                out = job.validate(json.loads(choice["message"]["content"]))
                attempts.append((status, "ok", usage))
                return out, attempts, limited
            except HTTPError as err:
                status = err.code
                try:
                    error = json.load(err).get("error", {})
                except (ValueError, OSError):
                    error = {}
                finally:
                    err.close()
                code = str(error.get("code", ""))
                message = str(error.get("message", "")).replace(self.key, "[redacted]")[:220]
                attempts.append((status, code or "http_error", usage))
                if code in {"1113", "1308", "1309", "1310", "1311", "1313", "1314", "1315", "1316"} or status not in (408, 429, 500, 502, 503, 504):
                    raise RequestFailure(f"HTTP {status}, code {code}: {message}", attempts) from None
                limited |= status == 429
                try:
                    retry_after = float(err.headers.get("Retry-After", 0))
                except ValueError:
                    pass
            except (URLError, OSError) as err:
                attempts.append((status, type(err).__name__, usage))
            except (ValueError, LookupError, TypeError) as err:
                attempts.append((status, "output:" + type(err).__name__ + ":" + str(err)[:100], usage))
                malformed_responses += 1
                if malformed_responses >= 2:
                    raise RequestFailure(f"{job.name} returned an invalid result twice: {err}", attempts) from None
                correction = " Check every required field and numeric constraint before emitting valid JSON."
            if attempt < 4:
                time.sleep(min(max(retry_after, 1.5 * (2 ** attempt) + random.random()), 45))
        raise RequestFailure(f"{job.name} could not be completed after five attempts", attempts, limited)


class RunCache:
    def __init__(self, path, report, client=None, workers=4):
        self.conn = sqlite3.connect(path, timeout=20)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS results(
            job TEXT PRIMARY KEY, payload_sha TEXT NOT NULL, value TEXT NOT NULL
        )""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS attempts(
            job TEXT NOT NULL, at TEXT NOT NULL, http INTEGER, outcome TEXT NOT NULL,
            input INTEGER NOT NULL, output INTEGER NOT NULL, thought INTEGER NOT NULL,
            cached_input INTEGER NOT NULL
        )""")
        self.conn.commit()
        self.client = client
        self.workers = workers
        self.active_limit = min(workers, 8)
        self.next_increase = time.monotonic() + 90
        self.next_decrease = 0.0
        self.report = report

    def adjust_parallelism(self, limited=False, now=None):
        if now is None:
            now = time.monotonic()
        if limited:
            self.next_increase = now + 120
            # Rate-limit responses from the same burst should trigger one decrease.
            if now >= self.next_decrease:
                self.active_limit = max(1, self.active_limit // 2)
                self.next_decrease = now + 20
        elif now >= self.next_increase and self.active_limit < self.workers:
            self.active_limit += 1
            self.next_increase = now + 90

    def statistics(self):
        row = self.conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(input), 0), COALESCE(SUM(output), 0), "
            "COALESCE(SUM(thought), 0), COALESCE(SUM(cached_input), 0), "
            "COUNT(CASE WHEN outcome!='ok' THEN 1 END) FROM attempts"
        ).fetchone()
        counts = dict(zip(["requests_recorded", "input_tokens", "output_tokens", "thought_tokens",
                           "cached_input_tokens", "failed_requests"], row))
        counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
        counts["completed_jobs"] = self.conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        counts["api_parallelism_limit"] = self.active_limit
        return counts

    def saved(self, job):
        row = self.conn.execute(
            "SELECT payload_sha, value FROM results WHERE job=?", (job.name,)
        ).fetchone()
        if row is None:
            return None
        if row[0] != job.digest:
            raise RuntimeError(f"Cached prompt differs for {job.name}; use a separate run directory")
        return json.loads(row[1])

    def save(self, job, records, value=None):
        now = datetime.now(timezone.utc).isoformat()
        with self.conn:
            self.conn.executemany("INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?)", [
                (job.name, now, status, reason, int(usage.get("prompt_tokens", 0)),
                 int(usage.get("completion_tokens", 0)),
                 int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)),
                 int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)))
                for status, reason, usage in records
            ])
            if value is not None:
                self.conn.execute("INSERT INTO results VALUES (?,?,?)",
                                  (job.name, job.digest, compact(value)))

    def run(self, jobs, stage):
        jobs = list({job.name: job for job in jobs}.values())
        output = {}
        missing = []
        for job in jobs:
            value = self.saved(job)
            if value is None:
                missing.append(job)
            else:
                output[job.name] = value
        self.report(stage, len(output), len(jobs), self.statistics())
        if not missing:
            return output
        if self.client is None:
            raise RuntimeError(f"Missing {len(missing)} cached requests in {stage}")
        queue = iter(missing)
        delayed = []
        pending = {}
        failure = None
        retry_counts = {}
        last_report = time.monotonic()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while True:
                self.adjust_parallelism()
                while failure is None and len(pending) < self.active_limit:
                    job = delayed.pop() if delayed else next(queue, None)
                    if job is None:
                        break
                    pending[pool.submit(self.client.execute, job)] = job
                if not pending:
                    break
                ready, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
                for future in ready:
                    job = pending.pop(future)
                    try:
                        value, records, limited = future.result()
                    except RequestFailure as error:
                        self.save(job, error.attempts)
                        transient = error.limited or all(
                            reason in {"URLError", "OSError", "TimeoutError", "ConnectionResetError"}
                            for _, reason, _ in error.attempts
                        )
                        if transient and retry_counts.get(job.name, 0) < 20:
                            retry_counts[job.name] = retry_counts.get(job.name, 0) + 1
                            # Give a transient cross-network/API disconnect time to clear
                            # before the same request is submitted again.
                            time.sleep(min(2.0 * retry_counts[job.name], 15.0))
                            self.adjust_parallelism(limited=True)
                            delayed.append(job)
                        else:
                            failure = error
                    else:
                        self.save(job, records, value)
                        output[job.name] = value
                        if limited:
                            self.adjust_parallelism(limited=True)
                if time.monotonic() - last_report >= 15:
                    self.report(stage, len(output), len(jobs), self.statistics())
                    last_report = time.monotonic()
        self.report(stage, len(output), len(jobs), self.statistics())
        if failure:
            raise failure
        return output
