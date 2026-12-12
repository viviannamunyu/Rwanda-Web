
import streamlit as st
from src.search import search

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Rwanda Web Search",
    page_icon="🇷🇼",
    layout="wide"
)

# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("🇷🇼 Rwanda Web Search")
st.write(
    "Explore and search webpages collected from the Rwandan web."
)

st.divider()

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("Search settings")

number_of_results = st.sidebar.slider(
    "Number of results",
    min_value=5,
    max_value=20,
    value=10,
    step=5
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Results are ranked using TF-IDF and cosine similarity."
)

# --------------------------------------------------
# Search interface
# --------------------------------------------------

query = st.text_input(
    "What are you looking for?",
    placeholder="For example: Rwanda education, health, universities..."
)

search_button = st.button(
    "Search",
    type="primary"
)

# --------------------------------------------------
# Search results
# --------------------------------------------------

if search_button:

    if not query.strip():
        st.warning("Please enter a search query.")

    else:
        with st.spinner("Searching the Rwandan web..."):

            try:
                results = search(
                    query.strip(),
                    k=number_of_results
                )

                if not results:
                    st.warning("No matching webpages were found.")

                else:
                    st.subheader(
                        f"Search results for: {query}"
                    )

                    st.caption(
                        f"{len(results)} results found"
                    )

                    for i, result in enumerate(results, start=1):

                        with st.container():

                            st.markdown(
                                f"### {i}. {result.get('title') or 'Untitled page'}"
                            )

                            st.caption(
                                f"Domain: {result.get('domain', 'Unknown')} "
                                f"| Relevance score: "
                                f"{result.get('score', 0):.4f}"
                            )

                            st.write(
                                result.get(
                                    "snippet",
                                    "No preview available."
                                )
                            )

                            url = result.get("address")

                            if url:
                                st.markdown(
                                    f"[Open original webpage]({url})"
                                )

                            st.divider()

            except Exception as error:
                st.error(
                    f"An error occurred while searching: {error}"
                )

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("---")
st.caption(
    "Rwanda Web Project | Big Data Analytics"
)
