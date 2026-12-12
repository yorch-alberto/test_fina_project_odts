
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from analysis_service import analyze_uploaded_video

from database import init_db, DB_PATH

from repository import (
    get_analyses,
    get_objects,
    get_events,
    get_trajectories,
    get_dashboard_stats
)


# =========================================
# APPLICATION CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Object Transfer Analyzer",
    page_icon="🎥",
    layout="wide"
)

init_db()

st.sidebar.title("Object Transfer Analyzer")
st.sidebar.caption("Video intelligence platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "New analysis",
        "Analysis history",
        "Object explorer",
        "Transfer network",
        "Database"
    ]
)

st.sidebar.divider()
st.sidebar.success("SQLite connected")

analyses = get_analyses()


# =========================================
# HELPER FUNCTIONS
# =========================================

def select_analysis():

    if analyses.empty:

        st.warning("No analyses in the database.")
        st.stop()

    labels = {
        int(row["id"]): (
            f"{row['video_name']} "
            f"(Analysis #{row['id']})"
        )
        for _, row in analyses.iterrows()
    }

    analysis_id = st.selectbox(
        "Select video analysis",
        options=list(labels.keys()),
        format_func=lambda x: labels[x]
    )

    selected = analyses[
        analyses["id"] == analysis_id
    ].iloc[0]

    return analysis_id, selected


def show_video(path, start_time=0):

    if path and Path(path).is_file():

        st.video(
            Path(path).read_bytes(),
            format="video/mp4",
            start_time=int(start_time)
        )

    else:

        st.warning("Video file not found.")


def show_trajectory(df):

    if df.empty:

        st.info("No trajectory observations.")
        return

    df = df.sort_values("frame").copy()

    df["holder"] = df["confirmed_holder"].apply(
        lambda x: (
            "Unknown"
            if pd.isna(x)
            else f"Person {int(x)}"
        )
    )

    # Avoid connecting missing observations
    df["segment"] = (
        df["frame"].diff().fillna(1) > 1
    ).cumsum().astype(str)

    fig = px.line(
        df,
        x="center_x",
        y="center_y",
        color="holder",
        line_group="segment",
        markers=True,
        hover_data=[
            "timestamp",
            "confidence",
            "association_status"
        ],
        title="Object movement path"
    )

    fig.update_yaxes(
        autorange="reversed",
        scaleanchor="x"
    )

    fig.update_layout(
        xaxis_title="Horizontal position (px)",
        yaxis_title="Vertical position (px)",
        height=550
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def show_transfer_graph(events):

    transfers = events[
        events["event_type"] == "transfer"
    ].dropna(
        subset=["from_person", "to_person"]
    )

    if transfers.empty:

        st.info("No person-to-person transfers detected.")
        return

    nodes = sorted(
        set(transfers["from_person"].astype(int))
        | set(transfers["to_person"].astype(int))
    )

    import networkx as nx

    graph = nx.DiGraph()

    graph.add_nodes_from(nodes)

    for _, event in transfers.iterrows():

        graph.add_edge(
            int(event["from_person"]),
            int(event["to_person"])
        )

    positions = nx.circular_layout(graph)

    fig = go.Figure()

    # Directed edges
    for source, target in graph.edges():

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        edge_events = transfers[
            (transfers["from_person"] == source)
            & (transfers["to_person"] == target)
        ]

        fig.add_annotation(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.5,
            arrowwidth=2,
            arrowcolor="#16A085",
            standoff=30,
            startstandoff=30
        )

        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=(y0 + y1) / 2,
            text=f"{len(edge_events)} transfer(s)",
            showarrow=False,
            yshift=20
        )

    # Person nodes
    fig.add_trace(go.Scatter(
        x=[positions[n][0] for n in nodes],
        y=[positions[n][1] for n in nodes],
        mode="markers+text",
        text=[f"P{n}" for n in nodes],
        textposition="middle center",
        textfont=dict(
            color="white",
            size=16
        ),
        marker=dict(
            size=65,
            color="#2563EB"
        ),
        hovertext=[
            f"Person {n}" for n in nodes
        ],
        hoverinfo="text"
    ))

    fig.update_layout(
        title="Person-to-person transfer network",
        showlegend=False,
        height=500,
        xaxis=dict(
            visible=False,
            range=[-1.6, 1.6]
        ),
        yaxis=dict(
            visible=False,
            range=[-1.6, 1.6],
            scaleanchor="x"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================
# PAGE 1: DASHBOARD
# =========================================

if page == "Dashboard":

    st.title("Analytics Dashboard")

    st.caption(
        "Overview of all completed video analyses"
    )

    stats = get_dashboard_stats()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Analyzed videos",
        int(stats["analyses"])
    )

    c2.metric(
        "Object tracks",
        int(stats["objects"])
    )

    c3.metric(
        "Detected transfers",
        int(stats["transfers"])
    )

    c4.metric(
        "Trajectory observations",
        int(stats["observations"])
    )

    st.divider()

    if not analyses.empty:

        c1, c2 = st.columns(2)

        with c1:

            fig = px.bar(
                analyses,
                x="video_name",
                y="object_tracks",
                title="Object tracks per video",
                color="video_name"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with c2:

            fig = px.bar(
                analyses,
                x="video_name",
                y="transfers",
                title="Detected transfers per video",
                color="video_name"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Processing performance")

        performance = analyses.copy()

        performance["processing_fps"] = (
            performance["frames"]
            / performance["processing_seconds"].replace(0, float("nan"))
        )

        fig = px.bar(
            performance,
            x="video_name",
            y="processing_fps",
            title="Processing speed (FPS)",
            text_auto=".2f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Recent analyses")

        st.dataframe(
            analyses[[
                "id",
                "video_name",
                "duration_seconds",
                "known_person_tracks",
                "object_tracks",
                "transfers",
                "status"
            ]],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Import your existing results first.")


# =========================================
# PAGE 2: ANALYSIS HISTORY
# =========================================


elif page == "New analysis":

    st.title("New Video Analysis")

    st.caption(
        "Upload a video and automatically detect "
        "object transfers between people."
    )

    uploaded_file = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    st.divider()

    st.subheader("Analysis configuration")

    col1, col2 = st.columns(2)

    with col1:

        model_name = st.selectbox(
            "Detection model",
            [
                "yolo11n.pt",
                "yolo11s.pt",
                "yolo11m.pt"
            ],
            help=(
                "Nano is faster. Small and Medium "
                "may provide better detection "
                "but require more processing time."
            )
        )

    with col2:

        confidence = st.slider(
            "Detection confidence",
            min_value=0.05,
            max_value=0.90,
            value=0.15,
            step=0.05
        )

    object_classes = {
        "Bottle": 39,
        "Book": 73
    }

    selected_classes = st.multiselect(
        "Objects to detect",
        options=list(object_classes.keys()),
        default=[
            "Bottle",
            "Book"
        ]
    )

    target_classes = [0] + [
        object_classes[name]
        for name in selected_classes
    ]

    st.info(
        "People are always detected automatically."
    )

    if uploaded_file is not None:

        st.subheader("Uploaded video")

        col1, col2 = st.columns(2)

        col1.metric(
            "File name",
            uploaded_file.name
        )

        col2.metric(
            "File size",
            f"{uploaded_file.size / 1024**2:.2f} MB"
        )

        if uploaded_file.name.lower().endswith(".mp4"):

            st.video(uploaded_file.getvalue())

        else:

            st.caption(
                "A browser-compatible preview will "
                "be available after analysis."
            )

    start_analysis = st.button(
        "Start analysis",
        type="primary",
        use_container_width=True,
        disabled=(
            uploaded_file is None
            or not selected_classes
        )
    )

    # =====================================
    # RUN ANALYSIS
    # =====================================

    if start_analysis:

        st.session_state.pop(
            "latest_analysis",
            None
        )

        st.divider()

        status_text = st.empty()
        progress_bar = st.progress(0.0)

        def update_progress(current, total):

            if total > 0:

                progress = min(
                    current / total,
                    1.0
                )

                progress_bar.progress(
                    progress,
                    text=(
                        f"Processing frames: "
                        f"{current}/{total}"
                    )
                )

            else:

                progress_bar.progress(
                    0.0,
                    text=f"Processed {current} frames"
                )

        def update_status(message):

            status_text.info(message)

        try:

            result = analyze_uploaded_video(
                uploaded_file=uploaded_file,
                model_name=model_name,
                confidence=confidence,
                target_classes=target_classes,
                progress_callback=update_progress,
                status_callback=update_status
            )

            st.session_state[
                "latest_analysis"
            ] = result

            progress_bar.progress(
                1.0,
                text="Analysis completed"
            )

            status_text.success(
                "Results saved to SQLite database."
            )

        except Exception as error:

            status_text.error("Analysis failed.")

            st.exception(error)

    # =====================================
    # DISPLAY COMPLETED ANALYSIS
    # =====================================

    if "latest_analysis" in st.session_state:

        result = st.session_state[
            "latest_analysis"
        ]

        summary = result["summary"]

        st.divider()

        st.subheader("Latest analysis results")

        st.caption(
            f"Analysis #{result['analysis_id']} — "
            f"{result['video_name']}"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Person tracks",
            summary["person_tracks"]
        )

        c2.metric(
            "Object tracks",
            summary["object_tracks"]
        )

        c3.metric(
            "Transfers",
            summary["transfers"]
        )

        c4.metric(
            "Processing FPS",
            summary["processing_fps"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Duration",
            f"{summary['duration_seconds']} s"
        )

        c2.metric(
            "Object coverage",
            f"{summary['object_frame_coverage_pct']}%"
        )

        c3.metric(
            "Processing time",
            f"{summary['processing_seconds']} s"
        )

        st.write(
            "**Detected object classes:**",
            summary["object_classes"] or "None"
        )

        tab1, tab2, tab3 = st.tabs([
            "Video comparison",
            "Detected events",
            "Download results"
        ])

        with tab1:

            left, right = st.columns(2)

            with left:

                st.subheader("Original video")

                show_video(
                    result["original_path"]
                )

            with right:

                st.subheader("Analyzed video")

                show_video(
                    result["processed_path"]
                )

        with tab2:

            events = get_events(
                result["analysis_id"]
            )

            if events.empty:

                st.info(
                    "No possession or transfer "
                    "events were detected."
                )

            else:

                st.dataframe(
                    events,
                    use_container_width=True,
                    hide_index=True
                )

        with tab3:

            result_path = Path(
                result["result_path"]
            )

            download_files = [
                (
                    "tracked_web.mp4",
                    "Download annotated video",
                    "video/mp4"
                ),
                (
                    "transfers.json",
                    "Download transfer events",
                    "application/json"
                ),
                (
                    "trajectories.csv",
                    "Download trajectories",
                    "text/csv"
                ),
                (
                    "object_history.json",
                    "Download object history",
                    "application/json"
                ),
                (
                    "metadata.json",
                    "Download analysis metadata",
                    "application/json"
                )
            ]

            for filename, label, mime in download_files:

                path = result_path / filename

                if path.exists():

                    st.download_button(
                        label=label,
                        data=path.read_bytes(),
                        file_name=filename,
                        mime=mime,
                        key=f"download_{filename}"
                    )

        st.success(
            "This analysis is now available in "
            "Analysis History, Object Explorer "
            "and Transfer Network."
        )

elif page == "Analysis history":

    st.title("Analysis History")

    analysis_id, selected = select_analysis()

    events = get_events(analysis_id)
    objects = get_objects(analysis_id)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Duration",
        f"{selected['duration_seconds']:.2f} s"
    )

    c2.metric(
        "Object tracks",
        int(selected["object_tracks"])
    )

    c3.metric(
        "Known person tracks",
        int(selected["known_person_tracks"])
    )

    c4.metric(
        "Transfers",
        int(selected["transfers"])
    )

    tab1, tab2, tab3 = st.tabs([
        "Video comparison",
        "Events",
        "Detected objects"
    ])

    with tab1:

        start_time = 0

        if not events.empty:

            event_options = {
                int(row["id"]): (
                    f"{row['timestamp']:.2f}s — "
                    f"{row['event_type']} — "
                    f"{row['object_class']}"
                )
                for _, row in events.iterrows()
            }

            selected_event = st.selectbox(
                "Jump to event",
                options=[None] + list(event_options),
                format_func=lambda x: (
                    "Beginning of video"
                    if x is None
                    else event_options[x]
                )
            )

            if selected_event is not None:

                start_time = float(
                    events.loc[
                        events["id"] == selected_event,
                        "timestamp"
                    ].iloc[0]
                )

        left, right = st.columns(2)

        with left:

            st.subheader("Original video")

            show_video(
                selected["original_path"],
                start_time
            )

        with right:

            st.subheader("Analyzed video")

            show_video(
                selected["processed_path"],
                start_time
            )

    with tab2:

        event_types = st.multiselect(
            "Event types",
            ["acquisition", "transfer", "release"],
            default=[
                "acquisition",
                "transfer",
                "release"
            ]
        )

        filtered = events[
            events["event_type"].isin(event_types)
        ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download events JSON",
            filtered.to_json(
                orient="records",
                indent=4
            ),
            file_name="events.json",
            mime="application/json"
        )

    with tab3:

        st.dataframe(
            objects,
            use_container_width=True,
            hide_index=True
        )


# =========================================
# PAGE 3: OBJECT EXPLORER
# =========================================

elif page == "Object explorer":

    st.title("Object Explorer")

    analysis_id, selected = select_analysis()

    objects = get_objects(analysis_id)
    trajectories = get_trajectories(analysis_id)
    events = get_events(analysis_id)

    if objects.empty:

        st.info("No detected objects.")
        st.stop()

    object_classes = sorted(
        objects["class_name"].unique()
    )

    selected_class = st.selectbox(
        "Object class",
        object_classes
    )

    filtered_objects = objects[
        objects["class_name"] == selected_class
    ]

    object_id = st.selectbox(
        "Object tracking ID",
        filtered_objects["track_id"].tolist()
    )

    obj = trajectories[
        trajectories["object_id"] == object_id
    ].copy()

    obj_events = events[
        events["object_id"] == object_id
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Object",
        f"{selected_class} #{object_id}"
    )

    c2.metric(
        "Observations",
        len(obj)
    )

    c3.metric(
        "Transfers",
        int(
            (obj_events["event_type"] == "transfer").sum()
        )
    )

    tab1, tab2, tab3 = st.tabs([
        "Movement path",
        "Possession timeline",
        "Object events"
    ])

    with tab1:

        show_trajectory(obj)

    with tab2:

        if not obj.empty:

            obj["holder"] = obj[
                "confirmed_holder"
            ].apply(
                lambda x: (
                    "Unknown"
                    if pd.isna(x)
                    else f"Person {int(x)}"
                )
            )

            fig = px.scatter(
                obj,
                x="timestamp",
                y="holder",
                color="holder",
                hover_data=[
                    "confidence",
                    "association_status"
                ],
                title="Object possession observations"
            )

            for _, event in obj_events.iterrows():

                if event["event_type"] == "transfer":

                    fig.add_vline(
                        x=float(event["timestamp"]),
                        line_dash="dash",
                        line_color="green"
                    )

            fig.update_layout(
                xaxis_title="Video time (seconds)",
                yaxis_title="Confirmed holder",
                height=350
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Holder estimates are displayed only "
                "at recorded object observations."
            )

    with tab3:

        st.dataframe(
            obj_events,
            use_container_width=True,
            hide_index=True
        )

    st.download_button(
        "Download object trajectory",
        obj.to_csv(index=False),
        file_name=f"object_{object_id}.csv",
        mime="text/csv"
    )


# =========================================
# PAGE 4: TRANSFER NETWORK
# =========================================

elif page == "Transfer network":

    st.title("Transfer Network")

    st.caption(
        "Directed relationships between tracked people"
    )

    analysis_id, selected = select_analysis()

    events = get_events(analysis_id)

    classes = sorted(
        events["object_class"].dropna().unique()
    )

    selected_classes = st.multiselect(
        "Filter object classes",
        classes,
        default=classes
    )

    events = events[
        events["object_class"].isin(selected_classes)
    ]

    show_transfer_graph(events)

    st.subheader("Transfer details")

    transfers = events[
        events["event_type"] == "transfer"
    ]

    st.dataframe(
        transfers,
        use_container_width=True,
        hide_index=True
    )


# =========================================
# PAGE 5: DATABASE
# =========================================

elif page == "Database":

    st.title("Database Overview")

    st.success("SQLite database connected")

    st.code(str(DB_PATH))

    stats = get_dashboard_stats()

    st.dataframe(
        pd.DataFrame([
            {
                "Table": "analyses",
                "Records": stats["analyses"]
            },
            {
                "Table": "persons",
                "Records": stats["known_person_tracks"]
            },
            {
                "Table": "objects",
                "Records": stats["objects"]
            },
            {
                "Table": "transfer_events",
                "Records": stats["events"]
            },
            {
                "Table": "trajectories",
                "Records": stats["observations"]
            }
        ]),
        hide_index=True,
        use_container_width=True
    )

    if DB_PATH.exists():

        st.metric(
            "Database size",
            f"{DB_PATH.stat().st_size / 1024:.2f} KB"
        )

    st.info(
        "Video files are stored on the filesystem. "
        "SQLite stores metadata, tracked identities, "
        "events and trajectory observations."
    )
