"""
File: app.py
Purpose: The main Streamlit application for the Multimodal Skin Disease Diagnosis System.
         Handles: persistent auth gate (login/signup), model inference (NLP + CNN + fusion),
         health tracking with trend analysis, result export, and follow-up notifications.

Run normally:   streamlit run app.py
Run demo mode:  streamlit run app.py -- --demo
  (Demo mode fires notifications in seconds instead of days for demonstration.)
"""

import streamlit as st
import os
import sys
import tempfile
import time
import speech_recognition as sr
import pandas as pd
from gtts import gTTS
from datetime import datetime
import io
import calendar
import re
import string

# Core pipeline
from src.nlp.predict import load_model as load_nlp_model, predict_symptom
from src.dip.predict import load_model as load_dip_model, predict_image
from src.fusion.fuse import fuse_predictions
from src.fusion.narrative import generate_specialist_narrative

# Supporting modules
from src.nlp.file_parser import extract_text_from_file
from src.fusion.data_export import export_txt, export_csv, export_pdf, export_docx
from src.auth.db import init_db
from src.auth.auth import signup, login, create_session, load_session, logout, delete_account_and_logout
from src.health.tracker import save_diagnosis, get_history, compute_trend
from src.notifications.notifier import (
    schedule_followup,
    trigger_immediate_test_notification,
    send_verification_otp,
    check_verification_otp,
    is_phone_verified,
    purge_orphaned_followup_jobs,
    get_whatsapp_sandbox_info,
    DEMO_MODE,
)


# ==============================================================================
# STARTUP — DB init & cleanup (runs once; safe to call every time)
# ==============================================================================
init_db()
purge_orphaned_followup_jobs()


# ==============================================================================
# PAGE CONFIG
# ==============================================================================
st.set_page_config(
    page_title="Skin Disease Diagnosis",
    page_icon="🩺",
    layout="wide"
)


# ==============================================================================
# SESSION STATE BOOTSTRAP
# ==============================================================================
# On every cold start, try to restore a previous session from the token file.
if "user" not in st.session_state:
    restored_user = load_session()
    st.session_state["user"] = restored_user  # None if no valid session

if "auth_mode" not in st.session_state:
    st.session_state["auth_mode"] = "signup"

# This key persists diagnosis results across Streamlit reruns so they don't
# flash and vanish when the script re-executes (the core bug in the old version).
if "current_diagnosis" not in st.session_state:
    st.session_state["current_diagnosis"] = None

# Store the symptom text and image flag that produced the current diagnosis
if "last_symptom_text" not in st.session_state:
    st.session_state["last_symptom_text"] = ""
if "last_image_used" not in st.session_state:
    st.session_state["last_image_used"] = False

# Demo mode settings — defaults from CLI flag, overridable in sidebar
if "demo_mode" not in st.session_state:
    st.session_state["demo_mode"] = DEMO_MODE
if "demo_interval" not in st.session_state:
    st.session_state["demo_interval"] = 30
if "symptom_input_text" not in st.session_state:
    st.session_state["symptom_input_text"] = ""
if "nlp_input_version" not in st.session_state:
    st.session_state["nlp_input_version"] = 0
if "last_processed_doc_id" not in st.session_state:
    st.session_state["last_processed_doc_id"] = None
if "last_extracted_doc_name" not in st.session_state:
    st.session_state["last_extracted_doc_name"] = None
if "last_processed_audio_id" not in st.session_state:
    st.session_state["last_processed_audio_id"] = None
if "last_transcribed_text" not in st.session_state:
    st.session_state["last_transcribed_text"] = None

# Two-phase account deletion flow: False = idle, True = awaiting confirmation
if "delete_account_pending" not in st.session_state:
    st.session_state["delete_account_pending"] = False

# Phone verification OTP flow (post-signup, Twilio trial)
if "phone_verify_pending" not in st.session_state:
    st.session_state["phone_verify_pending"] = False
if "phone_verify_code" not in st.session_state:
    st.session_state["phone_verify_code"] = None   # 6-digit code
if "phone_verify_number" not in st.session_state:
    st.session_state["phone_verify_number"] = ""
if "phone_verify_channel" not in st.session_state:
    st.session_state["phone_verify_channel"] = "sms"
if "phone_verify_restricted" not in st.session_state:
    st.session_state["phone_verify_restricted"] = False
if "phone_verify_message" not in st.session_state:
    st.session_state["phone_verify_message"] = ""
if "phone_verify_otp_sent" not in st.session_state:
    st.session_state["phone_verify_otp_sent"] = False  # True once Twilio Verify confirms dispatch

# OTP rate limiting: max 5 send attempts per hour per session
if "otp_send_attempts" not in st.session_state:
    st.session_state["otp_send_attempts"] = 0
if "otp_first_attempt_time" not in st.session_state:
    st.session_state["otp_first_attempt_time"] = None  # float (time.time()) or None


# ==============================================================================
# MODEL CACHING — loaded once into RAM regardless of reruns
# ==============================================================================
@st.cache_resource
def initialize_models():
    """
    Loads both the NLP (Bio_ClinicalBERT) and CNN (ConvNeXt-Base) models once.
    @st.cache_resource persists the return value across all Streamlit reruns.
    """
    nlp_model = load_nlp_model()
    dip_model, dip_classes, dip_device = load_dip_model()
    return nlp_model, dip_model, dip_classes, dip_device


nlp_model, dip_model, dip_classes, dip_device = initialize_models()


# ==============================================================================
# HELPERS
# ==============================================================================

def transcribe_audio(audio_bytes: bytes) -> str:
    """
    Converts raw audio bytes (from st.audio_input) into text via Google Web Speech API.
    Returns an empty string if transcription fails.
    """
    recognizer = sr.Recognizer()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        with sr.AudioFile(tmp_path) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        return ""
    except sr.RequestError:
        st.warning("⚠️ Could not reach the speech recognition service. Check your internet.")
        return ""
    finally:
        os.remove(tmp_path)


def synthesize_speech(text: str) -> bytes:
    """
    Converts a plain-text result summary into an MP3 audio clip via gTTS.
    Returns raw MP3 bytes for st.audio().
    """
    tts = gTTS(text=text, lang="en", slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def check_password_strength(password: str) -> tuple:
    """
    Evaluates password strength on a 0-5 scale.
    Returns (score, label, color) for UI display.

    Criteria checked:
        1. Length >= 8 characters
        2. Contains at least one lowercase letter
        3. Contains at least one uppercase letter
        4. Contains at least one digit
        5. Contains at least one special character
    """
    if not password:
        return (0, "Not Entered", "#888")

    score = 0
    if len(password) >= 8:
        score += 1
    if re.search(r"[a-z]", password):
        score += 1
    if re.search(r"[A-Z]", password):
        score += 1
    if re.search(r"\d", password):
        score += 1
    if re.search(r"[!@#$%^&*()_+\-=\[\]{}|;:,.<>?/~`]", password):
        score += 1

    if score <= 2:
        return (score, "Weak 🔴", "red")
    elif score <= 3:
        return (score, "Medium 🟡", "orange")
    elif score <= 4:
        return (score, "Good 🟢", "green")
    else:
        return (score, "Strong 💪", "green")


# ==============================================================================
# AUTH GATE — if not logged in, show login/signup and stop
# ==============================================================================

if st.session_state["user"] is None:

    st.title("🩺 Skin Disease Diagnosis System")
    if st.session_state["demo_mode"]:
        st.info(":material/science: **Demo Mode Active** — notifications fire every 30 seconds per day.")

    # Render Login first when user explicitly chose it; otherwise render Sign Up first.
    # Streamlit always activates the leftmost tab — swapping order is the only way to
    # control the default without JavaScript. auth_mode is set to "signup" on app launch,
    # logout, and account deletion, so new/returning users land directly on Sign Up.
    _want_login = (st.session_state.get("auth_mode") == "login")

    if _want_login:
        tab_login, tab_signup = st.tabs([":material/login: Log In", ":material/person_add: Sign Up"])
    else:
        tab_signup, tab_login = st.tabs([":material/person_add: Sign Up", ":material/login: Log In"])

    # ---- LOGIN TAB ----
    with tab_login:
        st.subheader("Welcome back")
        with st.form("login_form"):
            username_in = st.text_input("Username")
            password_in = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log In", use_container_width=True, type="primary")

        if submitted:
            if not username_in or not password_in:
                st.error("Please fill in both fields.")
            else:
                with st.spinner("Verifying credentials..."):
                    result = login(username_in, password_in)
                if result["success"]:
                    st.session_state["user"] = result["user"]
                    create_session(result["user"]["id"])
                    st.success(f"Welcome back, {result['user']['full_name']}!")
                    st.rerun()
                else:
                    st.error(result["error"])

    # ---- SIGNUP TAB ----
    # NOTE: This section does NOT use st.form() on purpose.
    # Streamlit forms suppress all reruns until submission, which prevents
    # the live password strength meter from updating as the user types.
    # Regular widgets trigger reruns on change, enabling real-time feedback.
    # Model loading is cached via @st.cache_resource so reruns are cheap.
    with tab_signup:
        st.subheader("Create your account")

        col_a, col_b = st.columns(2)
        with col_a:
            su_username  = st.text_input("Username *", key="su_username")
            su_full_name = st.text_input("Full Name *", key="su_full_name")
            su_email     = st.text_input("Email *", key="su_email")
            su_phone     = st.text_input("Phone Number * (10-digit Indian)", key="su_phone")

        with col_b:
            # Enhanced DOB: 3 dropdowns spanning 100+ years instead of
            # the decade-limited st.date_input calendar widget.
            st.markdown("**Date of Birth**")
            dob_col_y, dob_col_m, dob_col_d = st.columns(3)
            current_year = datetime.now().year
            with dob_col_y:
                su_dob_year = st.selectbox(
                    "Year",
                    options=list(range(current_year, 1919, -1)),
                    index=20,  # Default to ~20 years ago
                    key="su_dob_year",
                )
            with dob_col_m:
                su_dob_month = st.selectbox(
                    "Month",
                    options=list(range(1, 13)),
                    format_func=lambda m: calendar.month_name[m],
                    key="su_dob_month",
                )
            with dob_col_d:
                # Dynamically calculate max days for the selected month/year
                max_day = calendar.monthrange(su_dob_year, su_dob_month)[1]
                su_dob_day = st.selectbox(
                    "Day",
                    options=list(range(1, max_day + 1)),
                    key="su_dob_day",
                )

            su_gender = st.selectbox(
                "Gender",
                ["Prefer not to say", "Male", "Female", "Other"],
                key="su_gender",
            )

            # Password input with direct inline guidance
            su_pass = st.text_input(
                "Password *",
                type="password",
                key="su_pass",
                placeholder="Enter password (min 8 chars)",
                help="Requires minimum 8 characters with uppercase, lowercase, numbers, and symbols."
            )

            # Graphical 4-segment live password strength meter & client-side zero-lag tracker
            curr_pass = su_pass.strip() if su_pass else ""
            if curr_pass:
                pw_score, pw_label, pw_color = check_password_strength(curr_pass)
            else:
                pw_score, pw_label, pw_color = (0, "Not Entered", "#888")

            # Initial styling based on server state
            bar_colors = ["#333", "#333", "#333", "#333"]
            if pw_score == 1 or pw_score == 2:
                bar_colors = ["#ef4444", "#ef4444", "#333", "#333"]
            elif pw_score == 3:
                bar_colors = ["#f59e0b", "#f59e0b", "#f59e0b", "#333"]
            elif pw_score >= 4:
                bar_colors = ["#10b981", "#10b981", "#10b981", "#10b981"]

            st.markdown(
                f"""
                <div id="pw-meter-wrap" style="margin-top:-6px; margin-bottom:14px; background:#181b20; padding:10px 12px; border-radius:8px; border:1px solid #2d333b;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-size:12px; font-weight:600; color:#c9d1d9;">Password Strength</span>
                        <span id="pw-badge" style="font-size:11px; font-weight:700; color:{pw_color}; border:1px solid {pw_color}; border-radius:4px; padding:2px 8px;">
                            {pw_label}
                        </span>
                    </div>
                    <div style="display:flex; gap:4px; height:6px; margin-bottom:8px;">
                        <div id="pw-bar-1" style="flex:1; border-radius:3px; background:{bar_colors[0]}; transition:background 0.2s ease;"></div>
                        <div id="pw-bar-2" style="flex:1; border-radius:3px; background:{bar_colors[1]}; transition:background 0.2s ease;"></div>
                        <div id="pw-bar-3" style="flex:1; border-radius:3px; background:{bar_colors[2]}; transition:background 0.2s ease;"></div>
                        <div id="pw-bar-4" style="flex:1; border-radius:3px; background:{bar_colors[3]}; transition:background 0.2s ease;"></div>
                    </div>
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:4px; font-size:11px; color:#8b949e;">
                        <span id="hint-len">{'✔' if len(curr_pass)>=8 else '○'} 8+ characters</span>
                        <span id="hint-case">{'✔' if (re.search(r'[a-z]', curr_pass) and re.search(r'[A-Z]', curr_pass)) else '○'} Upper & lower case</span>
                        <span id="hint-num">{'✔' if re.search(r'\d', curr_pass) else '○'} Number (0-9)</span>
                        <span id="hint-sym">{'✔' if re.search(r'[!@#$%^&*()_+\-=\[\]{}|;:,.<>?/~`]', curr_pass) else '○'} Special symbol</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Client-side listener to update password strength with 0ms lag as the user types
            import streamlit.components.v1 as components
            components.html(
                """
                <script>
                function attachPasswordWatcher() {
                    const doc = window.parent.document;
                    if (!doc) return;
                    // Find the EXACT signup password input by aria-label
                    const pwInput = doc.querySelector('input[aria-label="Password *"]');
                    if (!pwInput) return;

                    const badge = doc.getElementById('pw-badge');
                    const bar1 = doc.getElementById('pw-bar-1');
                    const bar2 = doc.getElementById('pw-bar-2');
                    const bar3 = doc.getElementById('pw-bar-3');
                    const bar4 = doc.getElementById('pw-bar-4');
                    const hintLen = doc.getElementById('hint-len');
                    const hintCase = doc.getElementById('hint-case');
                    const hintNum = doc.getElementById('hint-num');
                    const hintSym = doc.getElementById('hint-sym');

                    function updateMeter(val) {
                        if (!badge || !bar1) return;
                        val = val || "";
                        if (val.length === 0) {
                            badge.textContent = "Not Entered";
                            badge.style.color = "#888";
                            badge.style.borderColor = "#444";
                            if (bar1) bar1.style.background = "#333";
                            if (bar2) bar2.style.background = "#333";
                            if (bar3) bar3.style.background = "#333";
                            if (bar4) bar4.style.background = "#333";
                            if (hintLen) hintLen.innerHTML = "○ 8+ characters";
                            if (hintCase) hintCase.innerHTML = "○ Upper & lower case";
                            if (hintNum) hintNum.innerHTML = "○ Number (0-9)";
                            if (hintSym) hintSym.innerHTML = "○ Special symbol";
                            return;
                        }

                        const hasLen = val.length >= 8;
                        const hasLower = /[a-z]/.test(val);
                        const hasUpper = /[A-Z]/.test(val);
                        const hasNum = /\\d/.test(val);
                        const hasSym = /[!@#$%^&*()_+\\-=\\[\\]{}|;:,.<>?/~`]/.test(val);

                        let score = 0;
                        if (hasLen) score += 1;
                        if (hasLower && hasUpper) score += 1;
                        if (hasNum) score += 1;
                        if (hasSym) score += 1;

                        if (hintLen) hintLen.innerHTML = (hasLen ? "<span style='color:#10b981'>✔ 8+ characters</span>" : "○ 8+ characters");
                        if (hintCase) hintCase.innerHTML = ((hasLower && hasUpper) ? "<span style='color:#10b981'>✔ Upper & lower case</span>" : "○ Upper & lower case");
                        if (hintNum) hintNum.innerHTML = (hasNum ? "<span style='color:#10b981'>✔ Number (0-9)</span>" : "○ Number (0-9)");
                        if (hintSym) hintSym.innerHTML = (hasSym ? "<span style='color:#10b981'>✔ Special symbol</span>" : "○ Special symbol");

                        if (score <= 1) {
                            badge.textContent = "Weak 🔴";
                            badge.style.color = "#ef4444";
                            badge.style.borderColor = "#ef4444";
                            bar1.style.background = "#ef4444";
                            bar2.style.background = "#333";
                            bar3.style.background = "#333";
                            bar4.style.background = "#333";
                        } else if (score === 2) {
                            badge.textContent = "Medium 🟡";
                            badge.style.color = "#f59e0b";
                            badge.style.borderColor = "#f59e0b";
                            bar1.style.background = "#f59e0b";
                            bar2.style.background = "#f59e0b";
                            bar3.style.background = "#333";
                            bar4.style.background = "#333";
                        } else if (score === 3) {
                            badge.textContent = "Good 🟢";
                            badge.style.color = "#84cc16";
                            badge.style.borderColor = "#84cc16";
                            bar1.style.background = "#84cc16";
                            bar2.style.background = "#84cc16";
                            bar3.style.background = "#84cc16";
                            bar4.style.background = "#333";
                        } else {
                            badge.textContent = "Strong 💪";
                            badge.style.color = "#10b981";
                            badge.style.borderColor = "#10b981";
                            bar1.style.background = "#10b981";
                            bar2.style.background = "#10b981";
                            bar3.style.background = "#10b981";
                            bar4.style.background = "#10b981";
                        }
                    }

                    // Run immediately on current field value
                    updateMeter(pwInput.value);

                    if (!pwInput.dataset.watcherAttached) {
                        pwInput.dataset.watcherAttached = "true";
                        pwInput.addEventListener('input', function(e) {
                            updateMeter(e.target.value);
                        });
                        pwInput.addEventListener('keyup', function(e) {
                            updateMeter(e.target.value);
                        });
                    }
                }
                setTimeout(attachPasswordWatcher, 50);
                setTimeout(attachPasswordWatcher, 200);
                setTimeout(attachPasswordWatcher, 600);
                </script>
                """,
                height=0,
            )

            su_pass2 = st.text_input(
                "Confirm Password *", type="password", key="su_pass2",
            )

        # Regular button instead of form_submit_button
        su_submitted = st.button(
            "Create Account",
            icon=":material/person_add:",
            use_container_width=True,
            type="primary",
            key="signup_btn",
        )

        if su_submitted:
            errors = []
            if not su_username:   errors.append("Username is required.")
            if not su_full_name:  errors.append("Full name is required.")
            if not su_email:      errors.append("Email is required.")
            if not su_phone:      errors.append("Phone number is required.")
            if not su_pass:       errors.append("Password is required.")
            if su_pass != su_pass2: errors.append("Passwords do not match.")
            if su_phone and (not su_phone.isdigit() or len(su_phone) != 10):
                errors.append("Phone must be a 10-digit number.")

            # Enforce minimum password strength
            if su_pass:
                pw_score, _, _ = check_password_strength(su_pass)
                if pw_score < 3:
                    errors.append(
                        "Password is too weak. It must be at least 8 characters "
                        "with uppercase, lowercase, digits, and a special character."
                    )

            if errors:
                for e in errors:
                    st.error(e)
            else:
                # Construct DOB string from the 3 dropdowns
                dob_str = f"{su_dob_year}-{su_dob_month:02d}-{su_dob_day:02d}"

                with st.spinner("Creating your account..."):
                    result = signup(
                        username=su_username,
                        full_name=su_full_name,
                        email=su_email,
                        phone=su_phone,
                        dob=dob_str,
                        gender=su_gender,
                        password=su_pass,
                    )
                if result["success"]:
                    st.session_state["user"] = result["user"]
                    create_session(result["user"]["id"])
                    st.success(f"Account created! Welcome, {result['user']['full_name']}!")

                    # ── Trigger Phone Verification for the new number ──
                    formatted_phone = su_phone.strip()
                    otp_res = send_verification_otp(formatted_phone, channel="sms")

                    st.session_state["phone_verify_pending"] = True
                    st.session_state["phone_verify_number"] = formatted_phone
                    st.session_state["phone_verify_code"] = otp_res["code"]
                    st.session_state["phone_verify_channel"] = "sms"
                    st.session_state["phone_verify_restricted"] = otp_res.get("trial_restricted", False)
                    st.session_state["phone_verify_message"] = otp_res.get("message", "")
                    st.session_state["phone_verify_otp_sent"] = otp_res.get("success", False)

                    # Initialize rate limit counters so the verification view recognizes the sent OTP
                    if otp_res.get("success"):
                        st.session_state["otp_send_attempts"] = 1
                        st.session_state["otp_first_attempt_time"] = time.time()

                    st.rerun()
                else:
                    st.error(result["error"])

    # Stop rendering the rest of the app until the user is logged in
    st.stop()


# ==============================================================================
# PHONE VERIFICATION INTERCEPT — runs OUTSIDE the auth gate
# After signup, st.rerun() sets the user in session state, which means the
# auth gate (if user is None) is skipped entirely on the next run. This block
# catches the logged-in-but-pending-OTP state BEFORE the main app renders.
# ==============================================================================
if st.session_state.get("phone_verify_pending") and st.session_state.get("user"):
    _phone_for_display = st.session_state.get("phone_verify_number", "your number")
    _expected_code     = st.session_state.get("phone_verify_code")
    _is_restricted     = st.session_state.get("phone_verify_restricted", False)
    _status_msg        = st.session_state.get("phone_verify_message", "")
    _attempts          = st.session_state.get("otp_send_attempts", 0)
    _first_ts          = st.session_state.get("otp_first_attempt_time")   # float or None

    # --- Rate-limit window reset: if first attempt was > 1 hour ago, reset counters ---
    _OTP_MAX_ATTEMPTS = 5
    _OTP_WINDOW_SECS  = 3600  # 1 hour
    if _first_ts is not None and (time.time() - _first_ts) > _OTP_WINDOW_SECS:
        st.session_state["otp_send_attempts"]      = 0
        st.session_state["otp_first_attempt_time"] = None
        _attempts = 0
        _first_ts = None

    _rate_limited = (_attempts >= _OTP_MAX_ATTEMPTS)

    st.title("📱 One-Time Phone Verification")
    st.caption(f"Verify your phone number (**{_phone_for_display}**) to enable automated SMS follow-up reminders.")
    st.markdown("---")

    # --- Step 1: Send OTP ---
    st.markdown("**1. Send Verification Code via SMS**")

    if _rate_limited:
        # Calculate remaining lockout time
        _elapsed   = time.time() - _first_ts if _first_ts else 0
        _remaining = max(0, int(_OTP_WINDOW_SECS - _elapsed))
        _mins, _secs = divmod(_remaining, 60)
        st.error(
            f"🚫 **OTP send limit reached.** You have used all {_OTP_MAX_ATTEMPTS} allowed "
            f"attempts for this hour.  \n"
            f"Please try again in **{_mins}m {_secs:02d}s**."
        )
    else:
        _remaining_attempts = _OTP_MAX_ATTEMPTS - _attempts
        if _attempts > 0:
            st.caption(f"⚠️ {_remaining_attempts} of {_OTP_MAX_ATTEMPTS} OTP sends remaining this hour.")

        if st.button("Send SMS OTP", icon=":material/sms:", use_container_width=True, type="primary", disabled=_rate_limited):
            with st.spinner("Dispatching SMS OTP..."):
                res = send_verification_otp(_phone_for_display, channel="sms")

            # Update rate-limit counters (count the attempt regardless of success)
            if st.session_state["otp_first_attempt_time"] is None:
                st.session_state["otp_first_attempt_time"] = time.time()
            st.session_state["otp_send_attempts"] = st.session_state.get("otp_send_attempts", 0) + 1

            # Store result metadata (code is None — Twilio Verify owns the OTP)
            st.session_state["phone_verify_channel"]    = "sms"
            st.session_state["phone_verify_code"]       = res.get("code")   # None with Verify API
            st.session_state["phone_verify_restricted"] = res.get("trial_restricted", False)
            st.session_state["phone_verify_message"]    = res.get("message", "")
            st.session_state["phone_verify_otp_sent"]   = res.get("success", False)

            # Conditional feedback: only celebrate if the SMS actually went through
            if res.get("success"):
                st.toast("📨 OTP sent successfully to your number!", icon="✅")
                time.sleep(1)
                st.rerun()
            else:
                st.error(f"❌ Failed to send OTP: {res.get('message', 'Unknown error.')}")
                time.sleep(2)
                st.rerun()


    # --- Step 2: Delivery Status ---
    _otp_sent = st.session_state.get("phone_verify_otp_sent", False)
    if _otp_sent:
        st.success(f"✅ {_status_msg}")
    elif _status_msg and not _otp_sent and _attempts > 0:
        st.error(f"❌ {_status_msg}")

    # --- Step 3: OTP Input & Backend Verification via Twilio ---
    st.markdown("**2. Enter 6-Digit Verification Code**")
    otp_in = st.text_input(
        "Verification Code:",
        max_chars=6,
        placeholder="Enter 6-digit OTP (e.g. 123456)",
        key="phone_otp_input_field",
        label_visibility="collapsed"
    )

    action_c1, action_c2 = st.columns([1, 1])
    with action_c1:
        if st.button("Verify OTP & Activate SMS", icon=":material/verified:", type="primary", use_container_width=True, key="verify_otp_submit_btn"):
            if not otp_in.strip():
                st.error("Please enter the 6-digit code.")
            elif not _otp_sent:
                st.error("Please send the OTP first before attempting verification.")
            else:
                with st.spinner("Verifying code with Twilio..."):
                    verify_res = check_verification_otp(_phone_for_display, otp_in.strip())
                if verify_res["approved"]:
                    st.success("🎉 Phone successfully verified! Automated SMS notifications are now active.")
                    st.session_state["phone_verify_pending"]       = False
                    st.session_state["phone_verify_code"]          = None
                    st.session_state["phone_verify_message"]       = ""
                    st.session_state["phone_verify_otp_sent"]      = False
                    st.session_state["otp_send_attempts"]          = 0
                    st.session_state["otp_first_attempt_time"]     = None
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(f"❌ {verify_res['message']}")

    with action_c2:
        if st.button("Continue to App (Skip Verification)", icon=":material/arrow_forward:", use_container_width=True, key="post_signup_continue"):
            st.session_state["phone_verify_pending"]   = False
            st.session_state["phone_verify_code"]      = None
            st.session_state["phone_verify_message"]   = ""
            st.session_state["phone_verify_otp_sent"]  = False
            st.session_state["otp_send_attempts"]      = 0
            st.session_state["otp_first_attempt_time"] = None
            st.rerun()

    st.markdown("---")
    st.caption("💬 WhatsApp notifications are planned as a future scope feature pending WhatsApp Business API approval.")

    st.stop()   # Halt rendering until phone verification is either completed or skipped


user = st.session_state["user"]

# ==============================================================================
# SIDEBAR — Settings & Demo Mode Controls
# ==============================================================================
with st.sidebar:
    st.header("Settings", icon=":material/settings:")

    # Demo mode toggle
    st.session_state["demo_mode"] = st.toggle(
        ":material/science: Demo Mode (fast notifications)",
        value=st.session_state["demo_mode"],
        help="When enabled, follow-up notifications fire in seconds instead of days."
    )

    if st.session_state["demo_mode"]:
        st.session_state["demo_interval"] = st.slider(
            "Demo interval (seconds per 'day')",
            min_value=10,
            max_value=120,
            value=st.session_state["demo_interval"],
            step=10,
            help="Each 'day' in notification scheduling equals this many seconds."
        )
        st.caption(
            f"⚡ **Schedule:** Day 1: **{st.session_state['demo_interval']}s**, "
            f"Day 3: **{3 * st.session_state['demo_interval']}s**, "
            f"Day 7: **{7 * st.session_state['demo_interval']}s**"
        )

    st.divider()

    # Manual notification testing
    st.markdown("**Outbound Channel Test**")
    st.caption("Verify your Email & SMS delivery instantly:")
    if st.button("Test Notifications Now", icon=":material/notifications_active:", use_container_width=True, key="sb_test_notif"):
        with st.spinner("Testing channels..."):
            # Pass the current diagnosis if one exists; otherwise None → neutral delivery test
            cond = None
            if st.session_state.get("current_diagnosis") and st.session_state["current_diagnosis"].get("prediction"):
                cond = st.session_state["current_diagnosis"]["prediction"]
            res_test = trigger_immediate_test_notification(
                user_name=user["full_name"],
                email=user["email"],
                phone=user["phone"],
                condition=cond
            )
        if res_test["email"]:
            st.success(f"📧 Email: {res_test['email_msg']}")
        else:
            st.error(f"📧 Email: {res_test['email_msg']}")

        if res_test["sms"]:
            st.success(f"📱 SMS: {res_test['sms_msg']}")
        else:
            st.error(f"📱 SMS: {res_test['sms_msg']}")

        st.caption("💬 WhatsApp: Future scope — pending WhatsApp Business API approval.")

    st.divider()

    # Clear diagnosis button
    if st.session_state["current_diagnosis"] is not None:
        if st.button("Clear Current Results", icon=":material/restart_alt:", use_container_width=True):
            st.session_state["current_diagnosis"] = None
            st.session_state["last_symptom_text"] = ""
            st.session_state["last_image_used"] = False
            st.rerun()

    st.divider()

    # Logout
    if st.button("Logout", icon=":material/logout:", use_container_width=True):
        logout(user["id"])
        st.session_state["user"] = None
        st.session_state["current_diagnosis"] = None
        st.session_state["symptom_input_text"] = ""
        st.session_state["last_processed_doc_id"] = None
        st.session_state["last_extracted_doc_name"] = None
        st.session_state["last_processed_audio_id"] = None
        st.session_state["last_transcribed_text"] = None
        st.session_state["delete_account_pending"] = False
        st.session_state["auth_mode"] = "signup"
        st.rerun()

    st.divider()

    # ── Delete Account (two-phase confirmation) ──────────────────────────────
    # Phase 1: idle — show the trigger button
    if not st.session_state["delete_account_pending"]:
        if st.button(
            "Delete Account",
            icon=":material/delete_forever:",
            use_container_width=True,
            type="secondary",
            key="sb_delete_account_trigger",
            help="Permanently delete your account and all associated data."
        ):
            st.session_state["delete_account_pending"] = True
            st.rerun()

    # Phase 2: confirmation — show the danger card
    else:
        st.markdown(
            """
            <div style="background:#3b1010; border:1px solid #ef4444;
                        border-radius:8px; padding:12px; margin-bottom:8px;">
                <span style="color:#ef4444; font-weight:700; font-size:13px;">
                    ⚠️ PERMANENT DELETION
                </span><br>
                <span style="color:#fca5a5; font-size:12px;">
                    This will erase your account, all diagnosis history, and all
                    session data. This action <b>cannot be undone</b>.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        confirm_text = st.text_input(
            "Type **DELETE** to confirm:",
            key="sb_delete_confirm_input",
            placeholder="DELETE",
            label_visibility="visible",
        )
        col_confirm, col_cancel = st.columns(2)
        with col_confirm:
            if st.button(
                "Confirm",
                use_container_width=True,
                type="primary",
                key="sb_delete_confirm_btn",
            ):
                if confirm_text.strip() == "DELETE":
                    user_id_to_delete = user["id"]
                    with st.spinner("Deleting your account..."):
                        success = delete_account_and_logout(user_id_to_delete)
                    if success:
                        st.session_state["user"] = None
                        st.session_state["current_diagnosis"] = None
                        st.session_state["last_symptom_text"] = ""
                        st.session_state["last_image_used"] = False
                        st.session_state["symptom_input_text"] = ""
                        st.session_state["last_processed_doc_id"] = None
                        st.session_state["last_extracted_doc_name"] = None
                        st.session_state["last_processed_audio_id"] = None
                        st.session_state["last_transcribed_text"] = None
                        st.session_state["delete_account_pending"] = False
                        st.session_state["auth_mode"] = "signup"
                        st.rerun()
                    else:
                        st.error("Deletion failed. Please try again.")
                else:
                    st.error("Type DELETE (all caps) to confirm.")
        with col_cancel:
            if st.button(
                "Cancel",
                use_container_width=True,
                key="sb_delete_cancel_btn",
            ):
                st.session_state["delete_account_pending"] = False
                st.rerun()


# ---- Top bar: user greeting ----
st.title("🩺 Multimodal Skin Disease Diagnosis System")

if st.session_state["demo_mode"]:
    st.info(
        f":material/science: **Demo Mode Active** — follow-up notifications fire every "
        f"**{st.session_state['demo_interval']}s** per \"day\". "
        f"Adjust in the sidebar."
    )

st.markdown(
    f"> **⚠️ Academic Notice:** For demonstrative purposes only. "
    f"Not a substitute for professional medical advice.  \n"
    f"> Logged in as **{user['full_name']}** (`{user['username']}`)"
)

st.divider()


# ==============================================================================
# HEALTH HISTORY — shown before the diagnosis form if history exists
# ==============================================================================
history = get_history(user["id"], limit=5)

if history:
    trend = compute_trend(history)
    with st.expander("📊 Your Health Trend (last sessions)", expanded=False):
        status_icon = {
            "improving":    "✅",
            "worsening":    "⚠️",
            "stable":       "📊",
            "new_finding":  "🔄",
            "first_entry":  "📋",
        }.get(trend["status"], "ℹ️")

        st.markdown(f"### {status_icon} {trend['message']}")

        # Confidence-over-time chart
        history_df = pd.DataFrame([
            {
                "Session": f"#{i+1}  {h['created_at'][:10]}",
                "Condition": h["prediction"].replace("_", " ").title(),
                "Confidence (%)": round(h["confidence"] * 100, 2),
            }
            for i, h in enumerate(reversed(history))
        ])
        st.line_chart(history_df, x="Session", y="Confidence (%)", use_container_width=True)

        # History table
        st.dataframe(history_df, use_container_width=True, hide_index=True)

    st.divider()


# ==============================================================================
# INPUT COLUMNS
# ==============================================================================
col1, col2 = st.columns(2)

with col1:
    st.header("1. Symptom Description", icon=":material/edit_note:")
    st.caption("Enter patient symptoms below. Use the toolbar icons to dictate via voice or attach medical files.")

    # Toolbar row: Taskbar with label, mic icon popover, and '+' attach file popover
    tb_col1, tb_col2, tb_col3 = st.columns([6, 1, 1])

    with tb_col1:
        st.markdown("**Clinical Notes**")

    with tb_col2:
        with st.popover("🎙️", help="Voice Dictation (Google Speech-to-Text)"):
            st.markdown("##### 🎙️ Voice Dictation")
            st.caption("Click the microphone below to record and transcribe symptoms:")
            audio_value = st.audio_input("Record Symptoms", key="voice_audio_input", label_visibility="collapsed")
            if audio_value is not None:
                audio_id = getattr(audio_value, "file_id", f"{len(audio_value.getvalue())}")
                if st.session_state.get("last_processed_audio_id") != audio_id:
                    with st.spinner("Transcribing audio..."):
                        transcribed = transcribe_audio(audio_value.getvalue())
                    st.session_state["last_processed_audio_id"] = audio_id
                    if transcribed and transcribed.strip():
                        st.session_state["last_transcribed_text"] = transcribed.strip()
                        if st.session_state["symptom_input_text"].strip():
                            st.session_state["symptom_input_text"] += " " + transcribed.strip()
                        else:
                            st.session_state["symptom_input_text"] = transcribed.strip()
                        st.session_state["nlp_input_version"] += 1
                        st.rerun()
                    else:
                        st.session_state["last_transcribed_text"] = None

                if st.session_state.get("last_transcribed_text"):
                    st.success(f'✅ Transcribed: *"{st.session_state["last_transcribed_text"]}"*')
                elif st.session_state.get("last_processed_audio_id") == audio_id and not st.session_state.get("last_transcribed_text"):
                    st.warning("Could not transcribe speech. Please speak clearly into your microphone.")
            else:
                st.session_state["last_processed_audio_id"] = None
                st.session_state["last_transcribed_text"] = None

    with tb_col3:
        with st.popover("➕", help="Attach Medical Records (.txt, .csv, .pdf, .docx)"):
            st.markdown("##### 📁 Attach Medical File")
            st.caption("Supported formats: `.txt`, `.csv`, `.pdf`, `.docx`")
            uploaded_doc = st.file_uploader(
                "Upload Document",
                type=["txt", "csv", "pdf", "docx"],
                key="doc_uploader",
                label_visibility="collapsed"
            )
            if uploaded_doc is not None:
                doc_id = getattr(uploaded_doc, "file_id", f"{uploaded_doc.name}_{uploaded_doc.size}")
                if st.session_state.get("last_processed_doc_id") != doc_id:
                    try:
                        with st.spinner("Extracting clinical text..."):
                            extracted = extract_text_from_file(uploaded_doc.getvalue(), uploaded_doc.name)
                        st.session_state["last_processed_doc_id"] = doc_id
                        if extracted and extracted.strip():
                            st.session_state["last_extracted_doc_name"] = uploaded_doc.name
                            if st.session_state["symptom_input_text"].strip():
                                st.session_state["symptom_input_text"] += "\n\n" + extracted.strip()
                            else:
                                st.session_state["symptom_input_text"] = extracted.strip()
                            st.session_state["nlp_input_version"] += 1
                            st.rerun()
                        else:
                            st.session_state["last_extracted_doc_name"] = None
                            st.warning("No readable symptom text found in file.")
                    except Exception as e:
                        st.session_state["last_processed_doc_id"] = doc_id
                        st.session_state["last_extracted_doc_name"] = None
                        st.error(f"Error parsing file: {e}")
                else:
                    if st.session_state.get("last_extracted_doc_name") == uploaded_doc.name:
                        st.success(f"✅ Extracted text from {uploaded_doc.name}")
            else:
                st.session_state["last_processed_doc_id"] = None
                st.session_state["last_extracted_doc_name"] = None

    # Main text input area.
    # Key includes a version counter — incrementing the counter on Clear creates a brand-new
    # widget, which means value="" is respected (Streamlit only uses value= on first render
    # of a given key; for existing keys it ignores value= and reads from session_state instead).
    symptom_text = st.text_area(
        "Patient Symptoms",
        value=st.session_state["symptom_input_text"],
        height=160,
        placeholder="E.g., I have intensely itchy, red scaly plaques on my elbows and scalp that have been peeling for three weeks...",
        label_visibility="collapsed",
        key=f"symptom_text_widget_{st.session_state['nlp_input_version']}",
    )
    # Synchronize manual edits back to session state
    st.session_state["symptom_input_text"] = symptom_text

    # Word count and clear shortcut
    meta_c1, meta_c2 = st.columns([3, 1])
    with meta_c1:
        word_count = len(symptom_text.split()) if symptom_text.strip() else 0
        st.caption(f":material/description: {word_count} words entered | Clinical NLP ready")
    with meta_c2:
        if symptom_text.strip():
            if st.button("Clear", icon=":material/delete:", key="clear_symptom_btn", use_container_width=True):
                st.session_state["symptom_input_text"] = ""
                st.session_state["nlp_input_version"] += 1  # new key → new widget → value="" honoured
                st.rerun()

with col2:
    st.header("2. Affected Skin Area", icon=":material/photo_camera:")
    st.caption("Upload a high-resolution photograph or capture one live using your camera.")

    tab_upload, tab_camera = st.tabs([":material/image: Upload Photograph", ":material/photo_camera: Camera Capture"])
    img_from_upload = None
    img_from_camera = None

    with tab_upload:
        img_from_upload = st.file_uploader(
            "Upload lesion photo (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
            key="dip_tab_uploader",
            help="High-resolution dermoscopy or clinical macro photograph"
        )

    with tab_camera:
        img_from_camera = st.camera_input(
            "Take a picture of the affected skin area",
            key="dip_tab_camera",
            help="Use your laptop webcam or mobile device rear camera"
        )

    uploaded_image = img_from_upload if img_from_upload is not None else img_from_camera

    if uploaded_image is not None:
        st.image(
            uploaded_image,
            caption="Lesion photograph ready for ConvNeXt-Base neural analysis",
            use_container_width=True
        )


# ==============================================================================
# DIAGNOSIS PRE-FLIGHT SUMMARY & TRIGGER
# ==============================================================================
st.divider()

# Pre-flight modality badges
pf_c1, pf_c2, pf_c3 = st.columns(3)
with pf_c1:
    has_text = bool(symptom_text.strip())
    st.markdown(f"**NLP Branch:** {'🟢 Ready' if has_text else '⚪ Not Provided'}")
    if has_text:
        words = symptom_text.strip().split()
        st.caption(f"{len(words)} words recorded")
with pf_c2:
    has_img = uploaded_image is not None
    st.markdown(f"**DIP Branch:** {'🟢 Ready' if has_img else '⚪ Not Provided'}")
    if has_img:
        st.caption("Lesion image loaded & preprocessed")
with pf_c3:
    if has_text and has_img:
        mode_str = "⚡ **Multimodal (60% Image / 40% Text)**"
    elif has_img:
        mode_str = "🖼️ **DIP Image Only (ConvNeXt-Base)**"
    elif has_text:
        mode_str = "📝 **Clinical NLP Only (Bio_ClinicalBERT)**"
    else:
        mode_str = "⚠️ **Awaiting Input**"
    st.markdown(f"**Execution Mode:**\n{mode_str}")

st.write("")
center_col = st.columns([1, 2, 1])[1]

with center_col:
    run_clicked = st.button(
        "Run Multimodal Diagnosis",
        icon=":material/medical_services:",
        use_container_width=True,
        type="primary"
    )

if run_clicked:
    if not symptom_text.strip() and uploaded_image is None:
        st.error("Please provide at least a symptom description OR an image.")
    else:
        with st.spinner("Running deep learning models..."):

            text_result  = None
            image_result = None

            # --- 1. NLP Branch ---
            if symptom_text.strip():
                text_result = predict_symptom(nlp_model, symptom_text)

            # --- 2. DIP Branch ---
            if uploaded_image is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                    tmp.write(uploaded_image.getvalue())
                    tmp_path = tmp.name
                image_result = predict_image(dip_model, dip_classes, dip_device, tmp_path)
                os.remove(tmp_path)

            # --- 3. Late Fusion (60% image / 40% text) ---
            final_result = fuse_predictions(text_result, image_result)

        # Store results in session state so they persist across reruns
        st.session_state["current_diagnosis"] = final_result
        st.session_state["last_symptom_text"] = symptom_text
        st.session_state["last_image_used"] = (uploaded_image is not None)

        # Save to history and schedule notifications only on new diagnosis
        if final_result.get("status") != "error":
            save_diagnosis(
                user_id=user["id"],
                result=final_result,
                symptom_text=symptom_text,
                image_used=(uploaded_image is not None),
            )

            # Use the sidebar demo_mode settings for notification scheduling
            if st.session_state["demo_mode"]:
                # Override the module-level interval with the user's slider value
                from src.notifications import notifier
                notifier.DEMO_MODE = True
                notifier.DEMO_INTERVAL_SECONDS = st.session_state["demo_interval"]

            schedule_followup(
                user_id=user["id"],
                user_name=user["full_name"],
                email=user["email"],
                phone=user["phone"],
                condition=final_result["prediction"],
            )


# ==============================================================================
# RESULTS DISPLAY — reads from session state, persists across reruns
# ==============================================================================

diagnosis = st.session_state["current_diagnosis"]

if diagnosis is not None:
    st.divider()

    if diagnosis["status"] == "error":
        st.error(f"Error: {diagnosis['message']}")
    else:
        st.success("✅ Analysis Complete!")

        saved_symptom = st.session_state.get("last_symptom_text", "")
        image_was_used = st.session_state.get("last_image_used", False)
        narrative = generate_specialist_narrative(diagnosis, saved_symptom, image_was_used)

        # ---- Clinical Status Card (Refined, Non-Overpowering) ----
        stat_col1, stat_col2 = st.columns([3, 1])
        with stat_col1:
            st.markdown(f"### 🩺 {narrative['formal_name']}")
            st.caption(f"Taxonomy: **{narrative['category']}** | Analysis: **{'Multimodal (Image + Symptoms)' if image_was_used and saved_symptom else ('DIP Dermoscopy' if image_was_used else 'Clinical NLP Text')}**")
        with stat_col2:
            st.markdown(
                f"<div style='text-align:right; padding:8px 12px; background-color:{narrative['badge_bg']}; "
                f"border:1px solid {narrative['badge_color']}; border-radius:8px; display:inline-block;'>"
                f"<span style='font-size:16px; font-weight:700; color:{narrative['badge_color']};'>{narrative['confidence_str']} Confidence</span><br/>"
                f"<small style='color:#555;'>{narrative['certainty_label']}</small>"
                f"</div>",
                unsafe_allow_html=True
            )

        # ---- Urgency / Triage Notice ----
        if "Urgent" in narrative["urgency"]:
            st.error(f"🚨 **Clinical Triage Advisory:** {narrative['urgency']}")
        elif "Prompt" in narrative["urgency"] or "Timely" in narrative["urgency"]:
            st.warning(f"⚠️ **Clinical Triage Advisory:** {narrative['urgency']}")
        else:
            st.info(f"ℹ️ **Clinical Triage Advisory:** {narrative['urgency']}")

        if diagnosis["status"] == "inconclusive":
            st.warning("⚠️ **Inconclusive Lesion Analysis:** No distinct lesion pattern could be isolated. Predictions are too closely divided (top margin < 10%). Please ensure the camera is focused directly on a localized skin abnormality.")
        elif diagnosis["status"] == "low_confidence":
            st.warning("⚠️ **Low Statistical Concordance:** Clinical presentation does not cleanly align with single-disease benchmarks. Consider secondary differentials below.")

        # ---- Specialist Consultation Narrative Container ----
        with st.container(border=True):
            st.markdown("#### Specialist Consultation Assessment")
            st.markdown(narrative["lead_paragraph"])

            col_diag_a, col_diag_b = st.columns(2)
            with col_diag_a:
                st.markdown("##### Morphological & Clinical Indicators Observed")
                for finding in narrative["visual_findings"]:
                    st.markdown(f"• {finding}")

            with col_diag_b:
                st.markdown("##### Recommended Next Clinical Actions")
                for action in narrative["clinical_actions"]:
                    st.markdown(f"1. {action}")

            st.markdown("##### Differential Diagnosis Analysis")
            st.markdown(narrative["differential_analysis"])

            if narrative.get("red_flags"):
                rf_list = "\n".join([f"• **{rf}**" for rf in narrative["red_flags"]])
                st.error(f"**🚨 Red-Flag Symptoms Requiring Immediate Emergency Care:**\n\n{rf_list}")

        # ---- Audio Readout (Specialist Spoken Consultation) ----
        try:
            audio_bytes_tts = synthesize_speech(narrative["tts_script"])
            st.markdown("#### 🔊 Spoken Consultation Summary")
            st.audio(audio_bytes_tts, format="audio/mp3", autoplay=False)
        except Exception:
            st.caption("Audio consultation unavailable — check internet connection.")

        # ---- Class Probabilities (Tucked into a clean expander) ----
        with st.expander("📊 Detailed Model Probability Distribution", expanded=False):
            probs = diagnosis["probabilities"]
            df_probs = pd.DataFrame({
                "Condition": [k.replace("_", " ").title() for k in probs],
                "Probability (%)": [v * 100 for v in probs.values()]
            }).sort_values(by="Probability (%)", ascending=False)
            st.bar_chart(df_probs, x="Condition", y="Probability (%)")
            st.dataframe(df_probs, use_container_width=True, hide_index=True)

        # --- Notification confirmation ---
        if st.session_state["demo_mode"]:
            interval = st.session_state["demo_interval"]
            interval_str = f"at Day 1, 3, 7, 14, 21, and 30 (Day 1 fires at {interval}s in demo mode)"
        else:
            interval_str = "at Day 3, 7, 14, 21, and 30"

        st.info(
            f"📬 **Follow-up Notifications Scheduled:** {interval_str} "
            f"via **Email** and **SMS** to **{user['email']}** and **{user['phone']}**."
        )

        if st.button("Send Test Follow-Up Now (Email & SMS)", icon=":material/send:", use_container_width=True, key="res_test_notif"):
            with st.spinner("Dispatching live notifications..."):
                test_res = trigger_immediate_test_notification(
                    user_name=user["full_name"],
                    email=user["email"],
                    phone=user["phone"],
                    condition=diagnosis["prediction"]
                )
            col_nt1, col_nt2 = st.columns(2)
            with col_nt1:
                if test_res["email"]:
                    st.success(f"📧 **Email**\n\n{test_res['email_msg']}")
                else:
                    st.error(f"📧 **Email**\n\n{test_res['email_msg']}")
            with col_nt2:
                if test_res["sms"]:
                    st.success(f"📱 **SMS**\n\n{test_res['sms_msg']}")
                else:
                    st.error(f"📱 **SMS**\n\n{test_res['sms_msg']}")
            st.caption("💬 WhatsApp notifications are planned as a future feature.")

        # ==========================================================
        # EXPORT / DOWNLOAD
        # ==========================================================
        st.markdown("### :material/download: Download Report")
        st.caption("Save your diagnosis result in your preferred format.")

        saved_symptom = st.session_state["last_symptom_text"]
        fname_base = f"diagnosis_{user['username']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4)

        with dl_col1:
            st.download_button(
                label="TXT",
                icon=":material/description:",
                data=export_txt(diagnosis, saved_symptom),
                file_name=f"{fname_base}.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with dl_col2:
            st.download_button(
                label="CSV",
                icon=":material/table_chart:",
                data=export_csv(diagnosis, saved_symptom),
                file_name=f"{fname_base}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl_col3:
            st.download_button(
                label="PDF",
                icon=":material/picture_as_pdf:",
                data=export_pdf(diagnosis, saved_symptom),
                file_name=f"{fname_base}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with dl_col4:
            st.download_button(
                label="DOCX",
                icon=":material/article:",
                data=export_docx(diagnosis, saved_symptom),
                file_name=f"{fname_base}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )
