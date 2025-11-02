"""
Streamlit demo application for interactive recommendations.

Provides a UI to explore recommendations with different strategies and parameters.
"""

import streamlit as st
import pandas as pd

from src.api.service import get_service
from src.api.storage import Storage
from src.config import load_config

# Page config
st.set_page_config(
    page_title="RecSys-BERT-ALS Demo",
    layout="wide",
)


@st.cache_resource
def load_service_and_storage():
    """Load service and storage (cached)."""
    config = load_config()
    service = get_service()
    storage = Storage(items_path=config.paths.items_processed)
    return service, storage, config


def main():
    """Main Streamlit app."""
    st.title("RecSys-BERT-ALS Demo")
    st.markdown("*Hybrid Recommendation System with ALS and BERT*")

    # Load service and storage
    try:
        service, storage, config = load_service_and_storage()
    except Exception as e:
        st.error(f"Failed to load service: {e}")
        st.info("Make sure you have run the training pipeline first.")
        return

    # Sidebar controls
    st.sidebar.header("Configuration")

    # Get available users
    user_ids = list(service.user2idx.keys())
    default_user = config.demo.default_user if config.demo.default_user in user_ids else user_ids[0]

    selected_user = st.sidebar.selectbox(
        "Select User",
        options=user_ids[:100],  # Limit to first 100 for performance
        index=user_ids.index(default_user) if default_user in user_ids[:100] else 0,
    )

    k = st.sidebar.slider("Number of Recommendations (K)", min_value=5, max_value=50, value=20)

    strategy = st.sidebar.selectbox(
        "Recommendation Strategy",
        options=["hybrid", "als", "content"],
        index=0,
    )

    alpha = None
    if strategy == "hybrid":
        alpha = st.sidebar.slider(
            "Alpha (Blending Weight)",
            min_value=0.0,
            max_value=1.0,
            value=config.hybrid.alpha,
            step=0.05,
            help="0 = content-only, 1 = ALS-only",
        )

    exclude_seen = st.sidebar.checkbox("Exclude Already-Seen Items", value=True)

    # Generate recommendations button
    if st.sidebar.button("Generate Recommendations", type="primary"):
        st.session_state.refresh = True

    # Main content
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header(f"Recommendations for User: {selected_user}")

        # Show user history
        with st.expander("User History"):
            user_history = service.user_history.get(selected_user, [])
            if len(user_history) > 0:
                history_items = storage.get_items(user_history[:20])
                if history_items:
                    history_df = pd.DataFrame(history_items)[["item_id", "title", "category"]]
                    st.dataframe(history_df, use_container_width=True)
                else:
                    st.info("No item metadata available for history.")
            else:
                st.info("No interaction history found.")

    with col2:
        st.header("Strategy Info")
        if strategy == "hybrid":
            st.metric("ALS Weight", f"{alpha:.2f}")
            st.metric("Content Weight", f"{1-alpha:.2f}")
        elif strategy == "als":
            st.info("**ALS-only**: Uses collaborative filtering based on user-item interactions.")
        else:
            st.info("**Content-only**: Uses BERT embeddings for semantic similarity.")

    # Generate recommendations
    with st.spinner("Generating recommendations..."):
        try:
            recs_df = service.get_recommendations(
                user_id=selected_user,
                k=k,
                strategy=strategy,
                alpha=alpha,
                exclude_seen=exclude_seen,
            )

            if len(recs_df) == 0:
                st.warning("No recommendations found for this user.")
                return

            # Enrich with metadata
            item_ids = recs_df["item_id"].tolist()
            items_meta = storage.get_items(item_ids)
            items_meta_dict = {item["item_id"]: item for item in items_meta}

            # Add metadata to recs
            recs_df["title"] = recs_df["item_id"].map(
                lambda x: items_meta_dict.get(x, {}).get("title", "N/A")
            )
            recs_df["category"] = recs_df["item_id"].map(
                lambda x: items_meta_dict.get(x, {}).get("category", "N/A")
            )
            recs_df["description"] = recs_df["item_id"].map(
                lambda x: items_meta_dict.get(x, {}).get("description", "N/A")
            )

            # Display recommendations
            st.subheader(f"Top {k} Recommendations")

            # Summary metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Avg ALS Score", f"{recs_df['als_score'].mean():.3f}")
            with col2:
                st.metric("Avg Content Score", f"{recs_df['content_score'].mean():.3f}")
            with col3:
                st.metric("Avg Hybrid Score", f"{recs_df['hybrid_score'].mean():.3f}")

            # Display as cards
            for idx, row in recs_df.iterrows():
                with st.container():
                    col1, col2 = st.columns([3, 1])

                    with col1:
                        st.markdown(f"### {idx + 1}. {row['title']}")
                        st.markdown(f"**Item ID**: `{row['item_id']}`")
                        st.markdown(f"**Category**: {row['category']}")
                        st.markdown(f"**Description**: {row['description'][:200]}...")

                    with col2:
                        st.markdown("**Scores**")
                        st.progress(float(row['hybrid_score']), text=f"Hybrid: {row['hybrid_score']:.3f}")
                        st.caption(f"ALS: {row['als_score']:.3f}")
                        st.caption(f"Content: {row['content_score']:.3f}")

                        # Feedback buttons (simulation)
                        if st.button("Like", key=f"like_{row['item_id']}"):
                            storage.add_feedback(selected_user, row['item_id'], "click")
                            st.success("Feedback recorded!")

                    st.divider()

            # Download recommendations
            csv = recs_df.to_csv(index=False)
            st.download_button(
                label="Download Recommendations (CSV)",
                data=csv,
                file_name=f"recommendations_{selected_user}.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"Error generating recommendations: {e}")
            import traceback
            st.code(traceback.format_exc())

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "This demo showcases a hybrid recommendation system combining "
        "ALS (collaborative filtering) and BERT (content embeddings). "
        "Adjust the alpha slider to control the blend between the two approaches."
    )


if __name__ == "__main__":
    main()

