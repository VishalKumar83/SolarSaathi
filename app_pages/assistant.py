import streamlit as st

from solarsaathi.cached import get_knowledge_base
from solarsaathi.rag import answer_stream, llm_available

st.title("Ask about PM Surya Ghar")
kb = get_knowledge_base()
st.caption(f"Answers come only from the documents in the knowledge folder ({len(kb.sources)} indexed: "
           f"{', '.join(kb.sources) or 'none'}), with the source passages shown.")

use_llm = llm_available()
if not use_llm:
    st.info("No Anthropic credentials found, so the assistant shows the most relevant passages "
            "instead of a written answer. Run `ant auth login` or set ANTHROPIC_API_KEY, then restart.",
            title="Search-only mode")

if "chat" not in st.session_state:
    st.session_state.chat = []  # list of {"role", "content", "sources"}

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for i, (label, text) in enumerate(msg["sources"], start=1):
                    st.markdown(f"**[{i}] {label}**")
                    st.caption(text)

suggestions = ["How much subsidy do I get for a 3 kW system?", "Is the subsidy a percentage of cost?",
               "What is the goal of the scheme?"]
question = st.chat_input("Ask a question about the scheme")
if not st.session_state.chat and not question:
    picked = st.pills("Try asking", suggestions, key="suggestion")
    question = picked or question

if question:
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    hits = kb.search(question)
    sources = [(c.label, c.text) for c, _ in hits]
    with st.chat_message("assistant"):
        if not hits:
            answer = "I couldn't find anything about that in the documents. Try pmsuryaghar.gov.in or your DISCOM."
            st.markdown(answer)
        elif use_llm:
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat[:-1]][-6:]
            try:
                answer = st.write_stream(answer_stream(question, hits, history))
            except Exception as exc:
                answer = f"The assistant couldn't reach Claude ({type(exc).__name__}). Relevant passages are below."
                st.markdown(answer)
        else:
            answer = "Most relevant passages from the documents:\n\n" + "\n\n".join(
                f"**[{i}]** {text[:400]}{'...' if len(text) > 400 else ''}" for i, (_, text) in enumerate(sources, 1))
            st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for i, (label, text) in enumerate(sources, start=1):
                    st.markdown(f"**[{i}] {label}**")
                    st.caption(text)
    st.session_state.chat.append({"role": "assistant", "content": str(answer), "sources": sources})
