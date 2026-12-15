
from datetime import datetime

import streamlit as st

from common import (
    load_models, load_history_from_disk, save_history_to_disk,
    get_risk_tier, build_flags, predict,
)


# Page config + session state

st.set_page_config(page_title="ScamShield — Job Risk Checker", layout="wide")

if "page" not in st.session_state:
    st.session_state.page = "Scan Job"
if "history" not in st.session_state:
    st.session_state.history = load_history_from_disk()
if "form_key" not in st.session_state:
    st.session_state.form_key = 0


# Sidebar navigation -- USER PAGES 

with st.sidebar:
    st.markdown("### 🛡️ ScamShield")
    st.caption("Catch scams before they catch you")
    st.markdown("---")

    for label in ["Scan Job", "Dashboard", "History", "About / Limitations"]:
        if st.button(label, use_container_width=True,
                     type="primary" if st.session_state.page == label else "secondary"):
            st.session_state.page = label

    st.markdown("---")
    st.caption(f"Total scans saved: {len(st.session_state.history)}")
    st.caption("Ruvini — HCL/IT/CYBR/2072")


# PAGE: Scan Job

if st.session_state.page == "Scan Job":
    with st.spinner("Loading models..."):
        vectorizer, clf, bert_model, tokenizer, device = load_models()

    st.markdown("##### NEW SCAN")
    st.title("Scan a job posting")
    st.write(
        "Paste a job posting and this system evaluates it using two "
        "independently trained text-and-metadata classification models."
    )

    if st.session_state.history:
        flagged_pct = round(
            100 * sum(1 for h in st.session_state.history if h["risk_score"] >= 65)
            / len(st.session_state.history)
        )
    else:
        flagged_pct = 0

    scol1, scol2, scol3 = st.columns(3)
    scol1.metric("Scans flagged high-risk", f"{flagged_pct}%")
    scol2.metric("Signals checked per scan", "2 models, 4 structural + language flags")
    scol3.metric("Avg. time per scan", "< 5 sec")

    st.markdown("---")

    main_col, side_col = st.columns([2, 1])

    with main_col:
        tab1, tab2, tab3 = st.tabs(["📝 Text Input", "🖼️ Upload Image", "🔗 Link URL"])

        with tab1:
            fk = st.session_state.form_key
            title = st.text_input("Job Title *", placeholder="e.g. Senior Backend Engineer", key=f"title_{fk}")
            company_name = st.text_input("Company Name (optional)", placeholder="e.g. Acme Corp", key=f"company_name_{fk}")
            description = st.text_area("Job Description *", height=130,
                                        placeholder="Paste the full job post — description, requirements, salary, contact details...",
                                        key=f"description_{fk}")
            requirements = st.text_area("Requirements (optional)", height=80, key=f"requirements_{fk}")
            benefits = st.text_area("Benefits (optional)", height=80, key=f"benefits_{fk}")
            company_profile = st.text_area("Company Profile (optional)", height=80, key=f"company_profile_{fk}")

            st.markdown("**Additional signals**")
            col1, col2, col3 = st.columns(3)
            with col1:
                telecommuting = st.checkbox("Telecommuting", key=f"telecommuting_{fk}")
            with col2:
                has_company_logo = st.checkbox("Has company logo", value=True, key=f"logo_{fk}")
            with col3:
                has_questions = st.checkbox("Has screening questions", key=f"questions_{fk}")

            analyze_clicked = st.button("Analyze Posting", type="primary", use_container_width=True)

        with tab2:
            st.info("**Coming soon...** Image scanning is on our roadmap. For now, paste the text instead.", icon=":material/construction:")
            st.file_uploader("Upload a screenshot)", disabled=True)

        with tab3:
            st.info("**Coming soon...** Link scanning is coming soon. Paste the posting text in the meantime.", icon=":material/construction:")
            st.text_input("Paste a job URL", disabled=True)

    with side_col:
        st.markdown("**Every scan checks**")
        st.markdown("""
        📄 **Listing text**
        Language patterns associated with fraudulent postings, identified via model interpretability analysis.

        🏷️ **Structural metadata**
        Company logo, screening questions, company profile, and benefits information presence.

        """)
        st.warning(
            ""
        )

    if analyze_clicked:
        if not title and not description:
            st.warning("Please enter at least a title or description.")
            st.session_state.last_result = None
        else:
            result = predict(
                title, description, requirements, benefits, company_profile,
                int(telecommuting), int(has_company_logo), int(has_questions),
                vectorizer, clf, bert_model, tokenizer, device,
            )
            combined_prob = (result["tfidf_prob"] + result["bert_prob"]) / 2
            risk_score = round(combined_prob * 100)

            st.session_state.last_result = {
                "result": result,
                "risk_score": risk_score,
                "title": title,
                "company_name": company_name,
                "full_text_raw": f"{title} {company_profile} {description} {requirements} {benefits}",
                "telecommuting": telecommuting,
                "has_company_logo": has_company_logo,
                "has_questions": has_questions,
                "has_profile": bool(company_profile.strip()),
                "has_benefits": bool(benefits.strip()),
                "form_key_used": fk,
            }

    stored = st.session_state.get("last_result")
    if stored and stored["form_key_used"] == st.session_state.form_key:
        result = stored["result"]
        risk_score = stored["risk_score"]
        tier_label, tier_color, tier_message = get_risk_tier(risk_score)

        structural_flags, language_flags = build_flags(
            stored["full_text_raw"], stored["telecommuting"], stored["has_company_logo"],
            stored["has_questions"], stored["has_profile"], stored["has_benefits"],
        )

        if not stored.get("logged"):
            st.session_state.history.append({
                "id": f"{datetime.now().timestamp():.6f}",
                "title": stored["title"] or "(untitled)",
                "company_name": stored.get("company_name") or "",
                "risk_score": risk_score,
                "tier": tier_label,
                "timestamp": datetime.now(),
                "tfidf_pred": result["tfidf_pred"],
                "bert_pred": result["bert_pred"],
                "review_status": "Model-only",
                "review_note": "",
            })
            stored["logged"] = True
            save_history_to_disk(st.session_state.history)

        st.markdown("---")
        st.markdown(
            f"""
            <div style="padding: 1.2rem; border-radius: 0.5rem; background-color: {tier_color}22; border: 2px solid {tier_color};">
                <div style="font-size: 0.9rem; color: {tier_color}; font-weight: 600;">RISK SCORE</div>
                <div style="font-size: 2.5rem; font-weight: 700; color: {tier_color};">{risk_score} / 100 — {tier_label}</div>
                <div style="font-size: 0.95rem; margin-top: 0.3rem;">{tier_message}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")
        fcol1, fcol2 = st.columns(2)
        with fcol1:
            st.markdown("**Structural Signals**")
            for flag_text, flag_type in structural_flags:
                st.markdown(f"{'⚠️' if flag_type == 'warning' else '✅'} {flag_text}")
        with fcol2:
            st.markdown("**Language Signals**")
            for flag_text, flag_type in language_flags:
                st.markdown(f"{'⚠️' if flag_type == 'warning' else '✅'} {flag_text}")

        st.markdown("---")
        st.markdown("**Underlying Model Comparison**")
        mcol1, mcol2 = st.columns(2)
        with mcol1:
            st.metric("TF-IDF + Logistic Regression", result["tfidf_pred"],
                       f"{result['tfidf_prob']:.1%} fraud confidence")
        with mcol2:
            st.metric("DistilBERT + structured features", result["bert_pred"],
                       f"{result['bert_prob']:.1%} fraud confidence")

        if result["tfidf_pred"] != result["bert_pred"]:
            st.info("The two underlying models disagree — a manual review of this posting is advisable.")

        st.markdown("---")
        if st.button("🔄 Scan Another Job", key="scan_another_bottom", use_container_width=True):
            st.session_state.form_key += 1
            st.session_state.last_result = None
            st.rerun()


# PAGE: Dashboard

elif st.session_state.page == "Dashboard":
    history = st.session_state.history

    st.markdown("##### OVERVIEW")
    st.title("Scan a new job in seconds")
    st.write(
        "Paste a posting and this system evaluates it using two independently "
        "trained models, scoring it on structural and language-based risk signals."
    )
    bcol1, bcol2 = st.columns([3, 1])
    with bcol2:
        if st.button("🔍 Start a scan", type="primary", use_container_width=True):
            st.session_state.page = "Scan Job"
            st.rerun()
    with bcol1:
        st.caption(" ")

    st.markdown("---")

    if not history:
        st.info("No scans yet. Click **Start a scan** above, or "
                "**Scan Job** in the sidebar, to analyze your first posting.")
    else:
        total_scans = len(history)
        high_risk = sum(1 for h in history if h["risk_score"] >= 65)
        safe = sum(1 for h in history if h["risk_score"] < 35)
        caution = total_scans - high_risk - safe

        main_col, dist_col = st.columns([1.3, 1])

        with main_col:
            st.markdown("#### Welcome back — let's protect your job search")
            st.write("A summary of postings analyzed so far.")

            m1, m2, m3 = st.columns(3)
            m1.metric("Total scans", total_scans)
            m2.metric("High-risk flagged", high_risk)
            m3.metric("Low-risk (safe)", safe)

        with dist_col:
            st.markdown("**Risk Distribution**")
            st.caption(f"Based on {total_scans} scan{'s' if total_scans != 1 else ''}")

            def pct(n):
                return round(100 * n / total_scans) if total_scans else 0

            st.markdown(f"🟢 **Low Risk** — {safe} ({pct(safe)}%)")
            st.progress(pct(safe) / 100)
            st.markdown(f"🟡 **Caution** — {caution} ({pct(caution)}%)")
            st.progress(pct(caution) / 100)
            st.markdown(f"🔴 **High Risk** — {high_risk} ({pct(high_risk)}%)")
            st.progress(pct(high_risk) / 100)

        st.markdown("---")
        st.markdown("#### Recent scans")

        recent = list(reversed(history))[:5]
        for h in recent:
            tier_icon = {"Low Risk": "✅", "Caution": "⚠️", "High Risk": "🚨"}.get(h["tier"], "")
            rcol1, rcol2, rcol3 = st.columns([3, 1, 1])
            with rcol1:
                label = h["title"]
                if h.get("company_name"):
                    label += f" — {h['company_name']}"
                st.markdown(f"**{label}**")
                time_str = h["timestamp"].strftime("%H:%M") if h.get("timestamp") else ""
                st.caption(time_str)
            with rcol2:
                st.markdown(f"**{h['risk_score']}**")
                st.caption("Score")
            with rcol3:
                st.markdown(f"{tier_icon} {h['tier']}")

        if len(history) > 5:
            st.caption(f"Showing 5 most recent of {len(history)} total scans. "
                       f"See the **History** page in the sidebar for the full list.")


# PAGE: History

elif st.session_state.page == "History":
    history = st.session_state.history

    st.markdown("##### SCAN HISTORY")
    st.title("Every job you've checked")
    st.write("Review past scans and revisit the flags each one raised. "
              "History is saved locally to this machine (scan_history.json) "
              "and persists across app restarts.")

    st.markdown("---")

    total = len(history)
    safe = sum(1 for h in history if h["risk_score"] < 35)
    caution = sum(1 for h in history if 35 <= h["risk_score"] < 65)
    risky = sum(1 for h in history if h["risk_score"] >= 65)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total scans", total)
    m2.metric("Rated safe", safe)
    m3.metric("Need review", caution)
    m4.metric("Flagged risky", risky)

    st.markdown("---")

    if not history:
        st.info("No scans yet. Run a scan from the **Scan Job** page to see it appear here.")
    else:
        search_col, filter_col = st.columns([2, 2])
        with search_col:
            search_term = st.text_input(
                "Search by job title or company",
                placeholder="Search by job title or company...",
                label_visibility="collapsed",
            )
        with filter_col:
            tier_filter = st.radio(
                "Filter by risk tier",
                options=["All", f"Safe ({safe})", f"Caution ({caution})", f"Risky ({risky})"],
                horizontal=True,
                label_visibility="collapsed",
            )

        tier_map = {
            f"Safe ({safe})": "Low Risk",
            f"Caution ({caution})": "Caution",
            f"Risky ({risky})": "High Risk",
        }

        filtered = list(reversed(history))
        if search_term:
            term_lower = search_term.lower()
            filtered = [
                h for h in filtered
                if term_lower in h["title"].lower()
                or term_lower in h.get("company_name", "").lower()
            ]
        if tier_filter != "All":
            filtered = [h for h in filtered if h["tier"] == tier_map.get(tier_filter)]

        st.caption(f"{len(filtered)} scan{'s' if len(filtered) != 1 else ''} found")

        if not filtered:
            st.write("No scans match your search or filter.")
        else:
            tier_icon = {"Low Risk": "✅", "Caution": "⚠️", "High Risk": "🚨"}
            for h in filtered:
                with st.container(border=True):
                    ccol1, ccol2, ccol3 = st.columns([3, 1, 1])
                    with ccol1:
                        st.markdown(f"**{h['title']}**")
                        if h.get("company_name"):
                            st.caption(h["company_name"])
                    with ccol2:
                        st.markdown(f"**{h['risk_score']}**")
                        st.caption("Score")
                    with ccol3:
                        st.markdown(f"{tier_icon.get(h['tier'], '')} {h['tier']}")
                        date_str = h["timestamp"].strftime("%b %d, %Y") if h.get("timestamp") else ""
                        st.caption(date_str)


# PAGE: About / Limitations

elif st.session_state.page == "About / Limitations":
    st.title("How ScamShield works")
    st.markdown("""
    ScamShield checks a posting's text and a few structural details things like whether there's a company logo, a profile, 
    screening questions and runs them through two models that each learned what fraud tends to look like. 
    One's a lighter, faster model; the other, DistilBERT, reads more context. We show you both, because they don't always agree, 
    and when they don't, that's worth knowing.

    The risk score is the average of what both models think, as a number out of 100.

    A few things worth knowing about how this was built: 
    The models were trained on real job postings, not live advertising data, which wasn't available to us at the time. 
    Job scams and ad scams share a lot of the same tricks: urgency, vague promises, thin company details, so the patterns transfer reasonably well, 
    but it's not a perfect substitute. We also noticed the simpler model leans a bit on job-category words (clerical roles, remote work) 
    alongside genuine red-flag language we're telling you that rather than smoothing it over.

    What ScamShield doesn't do: check a company registry, verify a domain, confirm a recruiter's identity, or pull real salary data. 
    It works with what's in front of it the text and the details you give it, nothing fetched from elsewhere.""")
