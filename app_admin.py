
import streamlit as st

from common import load_history_from_disk, save_history_to_disk


st.set_page_config(page_title="ScamShield — Admin Review", layout="wide")


ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "ruvi@26"  

if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

if not st.session_state.admin_authenticated:
    st.title("Admin sign-in")
    entered_username = st.text_input("Username")
    entered_password = st.text_input("Password", type="password")
    if st.button("Sign in", type="primary"):
        if entered_username == ADMIN_USERNAME and entered_password == ADMIN_PASSWORD:
            st.session_state.admin_authenticated = True
            st.rerun()
        else:
            st.error("That username or password isn't right.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = load_history_from_disk()

with st.sidebar:
    st.markdown("### 🔒 ScamShield Admin")
    st.caption("Human review queue")
    st.markdown("---")
    st.caption(f"Total scans in queue: {len(st.session_state.history)}")
    st.caption("Ruvini — HCL/IT/CYBR/2072")
    st.markdown("---")
    if st.button("Sign out"):
        st.session_state.admin_authenticated = False
        st.rerun()


history = st.session_state.history

st.markdown("##### ADMIN REVIEW")
st.title("Human review queue")
st.write(
    "This is where a person gets to overrule the models: confirm a call, "
    "flag something for another look, or just note why a decision stands."
)
st.warning(
    ""
)



if history:
    total = len(history)
    reviewed = sum(1 for h in history if h.get("review_status", "Model-only") != "Model-only")
    overrides = sum(
        1 for h in history
        if h.get("review_status") in ("Confirmed Fraudulent", "Confirmed Genuine")
        and h.get("review_status").replace("Confirmed ", "") not in (h.get("tier", ""))
    )
    disagreements = sum(1 for h in history if h.get("tfidf_pred") != h.get("bert_pred"))

    s1, s2, s3 = st.columns(3)
    s1.metric("Reviewed by a person", f"{reviewed} / {total}")
    s2.metric("Model disagreements", disagreements)
    s3.metric("Overrides vs. model tier", overrides)

st.markdown("---")


st.markdown("---")

if not history:
    st.info(
        "Nothing here yet — scan something in the main app and it'll show up."
    )
else:
    status_filter = st.selectbox(
        "Filter by review status",
        options=["All", "Model-only (needs review)", "Confirmed Fraudulent",
                  "Confirmed Genuine", "Needs More Review"],
    )

    filtered = list(reversed(history))
    if status_filter == "Model-only (needs review)":
        filtered = [h for h in filtered if h.get("review_status", "Model-only") == "Model-only"]
    elif status_filter != "All":
        filtered = [h for h in filtered if h.get("review_status") == status_filter]

    st.caption(f"{len(filtered)} posting{'s' if len(filtered) != 1 else ''} shown")

    if not filtered:
        st.write("No postings match this filter.")

    for h in filtered:
        entry_id = h.get("id")
        with st.container(border=True):
            hcol1, hcol2 = st.columns([3, 1])
            with hcol1:
                label = h["title"]
                if h.get("company_name"):
                    label += f" — {h['company_name']}"
                st.markdown(f"**{label}**")
                st.caption(
                    f"Risk score: {h['risk_score']}/100 ({h['tier']}) · "
                    f"TF-IDF: {h.get('tfidf_pred', 'n/a')} · "
                    f"DistilBERT: {h.get('bert_pred', 'n/a')}"
                )
            with hcol2:
                current_status = h.get("review_status", "Model-only")
                status_color = {
                    "Model-only": "🔵",
                    "Confirmed Fraudulent": "🔴",
                    "Confirmed Genuine": "🟢",
                    "Needs More Review": "🟡",
                }.get(current_status, "⚪")
                st.markdown(f"{status_color} **{current_status}**")
                
                if h.get("review_note"):
                    st.caption(f"Note: {h['review_note']}")


                note = st.text_input(
                "Reason for this review (optional)",
                value=h.get("review_note", ""),
                key=f"note_{entry_id}",
                placeholder="e.g. Verified company exists via other means",
                )


            ocol1, ocol2, ocol3, ocol4 = st.columns(4)
            with ocol1:
                if st.button("Confirm Fraudulent", key=f"fraud_{entry_id}", use_container_width=True):
                    for entry in st.session_state.history:
                        if entry.get("id") == entry_id:
                            entry["review_status"] = "Confirmed Fraudulent"
                            entry["review_note"] = note
                    save_history_to_disk(st.session_state.history)
                    st.rerun()
            with ocol2:
                if st.button("Confirm Genuine", key=f"genuine_{entry_id}", use_container_width=True):
                    for entry in st.session_state.history:
                        if entry.get("id") == entry_id:
                            entry["review_status"] = "Confirmed Genuine"
                            entry["review_note"] = note
                    save_history_to_disk(st.session_state.history)
                    st.rerun()
            with ocol3:
                if st.button("Needs More Review", key=f"more_{entry_id}", use_container_width=True):
                    for entry in st.session_state.history:
                        if entry.get("id") == entry_id:
                            entry["review_status"] = "Needs More Review"
                            entry["review_note"] = note
                    save_history_to_disk(st.session_state.history)
                    st.rerun()
            with ocol4:
                if st.button("Reset to Model-only", key=f"reset_{entry_id}", use_container_width=True):
                    for entry in st.session_state.history:
                        if entry.get("id") == entry_id:
                            entry["review_status"] = "Model-only"
                            entry["review_note"] = note
                    save_history_to_disk(st.session_state.history)
                    st.rerun()
