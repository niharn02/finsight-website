"""Server-side signup approval and administrator endpoints for FinSight."""
import os
import psycopg
import requests
from uuid import UUID
from flask import Blueprint, request, jsonify, current_app
from auth import get_supabase_user, admin_ids, SupabaseAuthConfigurationError

approval_bp = Blueprint("signup_approval", __name__)

def _db():
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not configured")
    return psycopg.connect(url)

def _admins():
    return admin_ids()

# Log only short UUID fragments for authorization diagnostics; never log bearer tokens.
def _admin_check(user_id):
    configured = _admins()
    allowed = user_id in configured
    if not allowed:
        current_app.logger.warning(
            "Admin allowlist mismatch: verified_user=%s configured_admins=%s",
            user_id[-8:], [admin_id[-8:] for admin_id in sorted(configured)]
        )
    return allowed

def _verified_user():
    scheme, sep, token = request.headers.get("Authorization", "").partition(" ")
    if not sep or scheme.lower() != "bearer":
        return None, (jsonify(error="Authentication required"), 401)
    try:
        return get_supabase_user(token.strip()), None
    except ConnectionError:
        return None, (jsonify(error="Authentication service unavailable"), 503)
    except SupabaseAuthConfigurationError:
        # A server misconfiguration is not a bad login; do not report it as one.
        return None, (jsonify(error="Authentication service is not configured"), 503)
    except Exception:
        return None, (jsonify(error="Invalid authentication session"), 401)

def _status(user_id):
    # Admin identities are explicitly configured on the server, not self-appointed.
    if user_id in _admins():
        return "approved"
    with _db() as conn:
        row = conn.execute("SELECT status FROM public.finsight_access_requests WHERE user_id=%s", (user_id,)).fetchone()
    return row[0] if row else "pending"

@approval_bp.get("/api/access/status")
def access_status():
    user, error = _verified_user()
    if error: return error
    try:
        status = _status(user["id"])
    except Exception:
        return jsonify(error="Access status could not be checked"), 503
    return jsonify(status=status, is_admin=user["id"] in _admins())

@approval_bp.post("/api/access/request")
def access_request():
    user, error = _verified_user()
    if error: return error
    if user["id"] in _admins():
        return jsonify(status="approved")
    try:
        with _db() as conn:
            conn.execute("""
                INSERT INTO public.finsight_access_requests(user_id,email,status)
                VALUES (%s,%s,'pending')
                ON CONFLICT(user_id) DO UPDATE SET email=EXCLUDED.email
                WHERE public.finsight_access_requests.status='pending'
            """, (user["id"], user.get("email")))
    except Exception:
        return jsonify(error="Signup request could not be saved"), 503
    return jsonify(status=_status(user["id"])), 200

@approval_bp.get("/api/admin/access-requests")
def admin_requests():
    user, error = _verified_user()
    if error: return error
    if not _admin_check(user["id"]): return jsonify(error="Forbidden: verified account is not in the configured administrator allowlist"), 403
    try:
        with _db() as conn:
            rows = conn.execute("SELECT user_id,email,status,created_at,updated_at FROM public.finsight_access_requests ORDER BY created_at DESC").fetchall()
        return jsonify(requests=[dict(user_id=str(r[0]),email=r[1],status=r[2],created_at=str(r[3]),updated_at=str(r[4])) for r in rows])
    except Exception:
        return jsonify(error="Access requests could not be loaded"), 503

@approval_bp.post("/api/admin/access-requests/<user_id>/<action>")
def admin_action(user_id, action):
    actor, error = _verified_user()
    if error: return error
    if not _admin_check(actor["id"]): return jsonify(error="Forbidden: verified account is not in the configured administrator allowlist"), 403
    if action not in {"approve","reject","revoke"}: return jsonify(error="Invalid action"), 400
    # Validate the route UUID before using it in database operations.
    try:
        target_id = str(UUID(user_id))
    except (ValueError, TypeError, AttributeError):
        return jsonify(error="Invalid user ID"), 400
    new_status = {"approve":"approved","reject":"rejected","revoke":"revoked"}[action]
    try:
        with _db() as conn:
            with conn.transaction():
                row=conn.execute("SELECT status FROM public.finsight_access_requests WHERE user_id=%s FOR UPDATE",(target_id,)).fetchone()
                if not row: return jsonify(error="Request not found"),404
                conn.execute("UPDATE public.finsight_access_requests SET status=%s,updated_at=now() WHERE user_id=%s",(new_status,target_id))
                conn.execute("INSERT INTO public.finsight_access_audit(actor_user_id,target_user_id,action,old_status,new_status) VALUES (%s,%s,%s,%s,%s)",(actor["id"],target_id,action,row[0],new_status))
                notification_message = "Your access request has been rejected by the admin." if action == "reject" else "Your FinSight access status is now " + new_status + "."
                conn.execute("INSERT INTO public.finsight_access_notifications(user_id,message) VALUES (%s,%s)",(target_id,notification_message))
        # Rejection is a permanent removal action: after recording the decision,
        # delete the rejected identity from Supabase Auth so it cannot sign in.
        if action == "reject":
            project_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
            service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
            if not project_url or not service_role_key:
                return jsonify(error="Rejection deletion is not configured. Set SUPABASE_SERVICE_ROLE_KEY."), 503
            try:
                response = requests.delete(
                    f"{project_url}/auth/v1/admin/users/{target_id}",
                    headers={
                        "apikey": service_role_key,
                        "Authorization": f"Bearer {service_role_key}",
                        "Accept": "application/json",
                    },
                    timeout=(3.05, 12),
                )
            except requests.RequestException:
                return jsonify(error="Request rejected, but the Supabase account could not be deleted. Please retry or review server logs."), 503
            if response.status_code not in (200, 204):
                return jsonify(error="Request rejected, but Supabase account deletion failed. Please retry."), 502
        return jsonify(status=new_status, deleted=(action == "reject"))
    except Exception:
        return jsonify(error="The access status could not be updated"), 503

@approval_bp.get("/api/access/notifications")
def access_notifications():
    user, error = _verified_user()
    if error: return error
    try:
        with _db() as conn:
            rows=conn.execute("SELECT notification_id,message,created_at,read_at FROM public.finsight_access_notifications WHERE user_id=%s ORDER BY created_at DESC LIMIT 50",(user["id"],)).fetchall()
        return jsonify(notifications=[dict(id=r[0],message=r[1],created_at=str(r[2]),read_at=str(r[3]) if r[3] else None) for r in rows])
    except Exception:
        return jsonify(error="Notifications could not be loaded"), 503
