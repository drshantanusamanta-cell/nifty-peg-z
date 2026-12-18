"""Password-protected owner section for data maintenance buttons.

The password is never stored in the code or the repo. Set it in Streamlit Cloud:
App → Settings → Secrets:   OWNER_PASSWORD = "your-password"
(or the OWNER_PASSWORD environment variable when running locally).
If no password is set, the owner tools stay locked for everyone.

(c) Dr Shantanu Samanta. For education only - not investment advice.
"""

from __future__ import annotations

import hmac
import os
import time

import streamlit as st

MAX_TRIES = 5          # wrong attempts per session before a cool-down
COOL_DOWN_S = 60


def _secret() -> str | None:
    try:
        v = st.secrets.get("OWNER_PASSWORD")
    except Exception:  # no secrets file configured
        v = None
    v = v or os.environ.get("OWNER_PASSWORD")
    return str(v) if v else None


def owner_gate() -> bool:
    """Render the unlock form (or the unlocked banner). Returns True when the owner is signed in."""
    ss = st.session_state
    if ss.get("owner_ok"):
        c1, c2 = st.columns([3, 2])
        c1.caption("🔓 Owner mode")
        if c2.button("Lock", key="owner_lock", width="stretch"):
            ss.owner_ok = False
            st.rerun()
        return True

    secret = _secret()
    if not secret:
        st.caption("Owner tools are switched off (no owner password is configured).")
        return False

    locked_until = ss.get("owner_locked_until", 0.0)
    if time.time() < locked_until:
        st.caption(f"Too many wrong attempts. Try again in {int(locked_until - time.time())} s.")
        return False

    with st.form("owner_login", clear_on_submit=True, border=False):
        pw = st.text_input("Owner password", type="password", key="owner_pw")
        submitted = st.form_submit_button("Unlock", width="stretch")
    if submitted:
        if hmac.compare_digest(pw.encode("utf-8"), secret.encode("utf-8")):
            ss.owner_ok = True
            ss.owner_tries = 0
            st.rerun()
        else:
            ss.owner_tries = ss.get("owner_tries", 0) + 1
            time.sleep(1.0)
            if ss.owner_tries >= MAX_TRIES:
                ss.owner_locked_until = time.time() + COOL_DOWN_S
                ss.owner_tries = 0
            st.error("Wrong password.")
    return False
