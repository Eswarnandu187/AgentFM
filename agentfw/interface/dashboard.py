"""Read models for the local dashboard. Never return raw model prompts or replies."""
from __future__ import annotations

import json
from datetime import datetime, timedelta

from ..contracts.common import utcnow
from ..infra.events import redact


def run_list(app):
    db = app.reader.db
    with app.lock:
        active = set(app.active)
    rows = db.query("""
        SELECT r.id, r.objective, r.status, r.created_at, r.finished_at,
               (SELECT max(at) FROM events WHERE run_id=r.id) last_event,
               count(t.id) total, count(CASE WHEN t.state='done' THEN 1 END) done,
               json_extract(r.config,'$.provider') provider, json_extract(r.config,'$.model') model
        FROM runs r LEFT JOIN tasks t ON t.run_id=r.id
        GROUP BY r.id ORDER BY r.created_at DESC
    """)
    runs = []
    cutoff = utcnow() - timedelta(minutes=10)
    for index, row in enumerate(rows):
        item = dict(row)
        unfinished = item["status"] in ("queued", "planning", "running")
        item["live"] = item["id"] in active
        item["stale"] = (unfinished and not item["live"] and
                         datetime.fromisoformat(item["last_event"] or item["created_at"]) < cutoff)
        item["number"] = len(rows) - index
        runs.append(item)
    return runs


def usage(db, run_id=None):
    where, params = (" WHERE run_id=?", (run_id,)) if run_id else ("", ())
    rows = db.query("""
        SELECT model_id, component, sum(1-cached) calls, sum(cached) hits,
               sum(1-ok) errors, sum(input_tokens) input, sum(output_tokens) output,
               round(avg(CASE WHEN cached=0 AND ok=1 THEN latency_ms END)) latency_ms
        FROM api_usage""" + where + " GROUP BY model_id, component ORDER BY calls DESC", params)
    return [dict(r) for r in rows]


def snapshot(app, run_id):
    o = app.reader
    db = o.db
    data = o.status(run_id)
    params = (run_id,)
    cfg = json.loads(db.scalar("SELECT config FROM runs WHERE id=?", params) or "{}")
    data["settings"] = {k: cfg.get(k) for k in ("provider", "model", "max_workers", "sandbox", "nim_rpm")}
    data["requirements"] = json.loads(db.scalar("SELECT body FROM requirements WHERE run_id=?", params) or "{}")
    data["usage"] = usage(db, run_id)
    data["tasks"] = []
    for row in db.query("SELECT body FROM tasks WHERE run_id=? ORDER BY json_extract(body,'$.created_at')", params):
        task = json.loads(row["body"])
        data["tasks"].append({k: task.get(k) for k in (
            "id", "title", "state", "kind", "objective", "files", "effort", "assigned_agent",
            "depends_on", "acceptance", "attempts", "usage", "created_at", "updated_at")})
        ref = task.get("checkpoint_ref") or ""
        data["tasks"][-1]["checkpoint"] = ref[:12] if not ref.startswith("{") else "manifest"
    data["events"] = [dict(r) for r in db.query(
        "SELECT rowid n,* FROM events WHERE run_id=? ORDER BY rowid DESC LIMIT 30", params)]
    data["stages"] = [dict(r) for r in db.query(
        "SELECT action,agent,status,min(at) first_at,max(at) last_at,count(*) count FROM events "
        "WHERE run_id=? GROUP BY action,agent,status ORDER BY last_at", params)]
    # Match each concurrent operation by task and actor. A transition ends
    # any unfinished work from a previous attempt or interrupted run.
    active = {}
    for e in db.query("SELECT rowid,action,agent,task_id,model,at,detail FROM events WHERE run_id=? AND action "
                      "IN ('model_requested','model_call','tool_started','tool_call','transition','run_resumed',"
                      "'run_finished','run_error') ORDER BY rowid", params):
        action = e["action"]
        key = (e["agent"], e["task_id"])
        if action in ("run_resumed", "run_finished", "run_error"):
            active.clear()
        elif action == "transition":
            active = {k: v for k, v in active.items() if k[1] != e["task_id"]}
        elif action in ("model_requested", "tool_started"):
            active[key] = dict(e)
        else:
            active.pop(key, None)
    data["pending"] = list(active.values())
    data["outcome"] = db.scalar("SELECT detail FROM events WHERE run_id=? AND action IN "
                                "('run_finished','run_error') ORDER BY rowid DESC LIMIT 1", params)
    data["checks"] = [dict(r) for r in db.query(
        "SELECT task_id, action, status, detail, at, refs FROM events WHERE run_id=? AND action IN "
        "('verification','integration_check','plan_review','plan_invalid','supervision') ORDER BY rowid DESC", params)]
    data["tools"] = [dict(r) for r in db.query(
        "SELECT id,task_id,tool,requested_by,decision,ok,error_type,duration_ms,at FROM tool_calls "
        "WHERE run_id=? ORDER BY rowid DESC", params)]
    data["calls"] = [dict(r) for r in db.query(
        "SELECT task_id,provider,model_id,component,cached,input_tokens,output_tokens,latency_ms,ok,error,at "
        "FROM api_usage WHERE run_id=? ORDER BY id DESC", params)]
    data["transitions"] = [dict(r) for r in db.query(
        "SELECT task_id,from_state,to_state,reason,actor,at FROM task_transitions "
        "WHERE task_id IN (SELECT id FROM tasks WHERE run_id=?) ORDER BY rowid DESC", params)]
    return data


def tool_detail(db, run_id, call_id):
    r = db.one("SELECT tool,args,output,decision,ok,error_type,duration_ms,at FROM tool_calls "
               "WHERE id=? AND run_id=?", (call_id, run_id))
    if not r:
        raise KeyError(call_id)
    result = dict(r)
    # File bodies can be large or sensitive. The Files view handles workspace reads.
    if r["tool"].split("@")[0] in ("read_file", "write_file", "delete_file", "list_files", "search_code"):
        try:
            path = json.loads(r["args"]).get("path", "")
        except ValueError:
            path = ""
        result["args"] = json.dumps({"path": path}) if path else None
        result["output"] = None
    else:
        for field in ("args", "output"):
            result[field] = redact(r[field] or "")[:12000]
    return result
