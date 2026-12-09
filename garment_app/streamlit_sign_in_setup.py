from collections.abc import Mapping

import streamlit as st
from streamlit.errors import StreamlitAPIException


def show_sign_in_setup(source_offer: str) -> bool:
    """Return whether the exclusive setup screen took over dispatch."""
    try:
        config = st.secrets.get("catalog_sign_in_setup")
    except (OSError, UnicodeError):
        return False
    if not isinstance(config, Mapping) or config.get("enabled") is not True:
        return False

    st.title("Catalog sign-in setup")
    st.caption("Sign-in diagnostics only. This screen grants no catalog role or review access.")
    st.markdown(source_offer)
    try:
        if st.user.get("is_logged_in") is not True:
            if st.button("Sign in with OpenID Connect", type="primary", key="setup_login"):
                st.login()
            return True

        if st.button("Sign out", key="setup_logout"):
            st.logout()
            return True

        st.caption("Reveal only in a private browser session. Do not share screenshots or these values.")
        if st.button("Reveal my issuer and subject", type="primary", key="setup_reveal"):
            issuer, subject = st.user.get("iss"), st.user.get("sub")
            if all(isinstance(value, str) and value.isprintable() and value.strip() for value in (issuer, subject)):
                st.text(f"Issuer (iss): {issuer}\nSubject (sub): {subject}")
            else:
                st.warning("The signed-in session did not provide both issuer and subject as usable text.")
    except (StreamlitAPIException, OSError, UnicodeError, ValueError):
        st.error("Sign-in or sign-out is unavailable. Check the private OIDC configuration and try again.")
    return True
