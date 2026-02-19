import streamlit as st


class Dashboard:

    def show(self, metrics):

        st.subheader("📊 Metrics Dashboard")

        # Basic metrics
        st.json(metrics)

        # Latency chart
        latency_data = {
            k: v for k, v in metrics.items()
            if "time" in k
        }

        if latency_data:
            st.subheader("⏱ Latency Breakdown")
            st.bar_chart(latency_data)

        # Cost + tokens
        st.subheader("💰 Cost Analysis")

        st.metric("Tokens Used", metrics.get("tokens", 0))
        st.metric("Estimated Cost ($)", metrics.get("estimated_cost", 0))