# Retrieval trace: Cypher, params, raw rows, subgraph plot + node/edge tables
"""
Renders the retrieval trace for an in-domain answer (Member 4):
  * detected intent and extracted entities (and which slots came from the cache)
  * graph results  -> subgraph drawing, node table, edge table, relationship statements
  * scalar results -> just the value(s)
  * the Cypher query and its parameters
  * the raw results
Out-of-scope refusals never call this (no trace for them).
"""

from __future__ import annotations

from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")  # Headless backend: Streamlit renders the figure itself

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from shared.intents import Intent
from shared.schemas import ExtractedEntities, GraphData, RetrievalResult

# One colour per Milestone 2 label (unknown labels fall back to grey)
LABEL_COLORS = {
    "Driver": "#e63946",
    "Constructor": "#457b9d",
    "Result": "#f4a261",
    "Race": "#2a9d8f",
    "Circuit": "#8d6cab",
    "Season": "#e9c46a",
    "Status": "#6c757d",
    "Qualifying": "#90be6d",
    "PitStop": "#f28482",
}
MAX_DRAWN_NODES = 60


# ---------------------------------------------------------------------------
# Pure helpers (testable without a running Streamlit app)
# ---------------------------------------------------------------------------

def nodes_table(graph: GraphData) -> pd.DataFrame:
    df = pd.DataFrame(graph.nodes)
    cols = [c for c in ("id", "label", "name") if c in df.columns]
    return df[cols + [c for c in df.columns if c not in cols]] if not df.empty else df


def edges_table(graph: GraphData) -> pd.DataFrame:
    df = pd.DataFrame(graph.edges)
    if df.empty:
        return df
    names = {n["id"]: n.get("name", n["id"]) for n in graph.nodes}
    df.insert(1, "source_name", df["source"].map(names))
    df["target_name"] = df["target"].map(names)
    return df


def draw_subgraph(graph: GraphData, max_nodes: int = MAX_DRAWN_NODES) -> plt.Figure:
    """Directed drawing of the retrieved subgraph, coloured by node label."""
    g = nx.DiGraph()
    for n in graph.nodes[:max_nodes]:
        g.add_node(n["id"], label=n.get("label", "?"), name=str(n.get("name", n["id"])))
    for e in graph.edges:
        if e["source"] in g and e["target"] in g:
            g.add_edge(e["source"], e["target"], type=e.get("type", ""))

    n_nodes = max(g.number_of_nodes(), 1)
    size = min(14, 5 + n_nodes * 0.25)
    fig, ax = plt.subplots(figsize=(size, size * 0.65))
    pos = nx.spring_layout(g, seed=42, k=1.6 / (n_nodes ** 0.5))

    labels_present = sorted({d["label"] for _, d in g.nodes(data=True)})
    for label in labels_present:
        ids = [n for n, d in g.nodes(data=True) if d["label"] == label]
        nx.draw_networkx_nodes(g, pos, nodelist=ids, node_color=LABEL_COLORS.get(label, "#adb5bd"),
                               node_size=900, ax=ax, label=label, edgecolors="black", linewidths=0.6)
    nx.draw_networkx_edges(g, pos, ax=ax, arrows=True, arrowsize=14, edge_color="#555",
                           node_size=900, connectionstyle="arc3,rad=0.05")
    nx.draw_networkx_labels(g, pos, labels={n: _short(d["name"]) for n, d in g.nodes(data=True)},
                            font_size=7, ax=ax)
    nx.draw_networkx_edge_labels(g, pos, edge_labels=nx.get_edge_attributes(g, "type"),
                                 font_size=6, font_color="#333", ax=ax)
    ax.legend(loc="upper left", fontsize=7, markerscale=0.4, frameon=False)
    ax.axis("off")
    fig.tight_layout()
    return fig


def _short(text: str, n: int = 22) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def compact_entities(e: ExtractedEntities) -> dict[str, Any]:
    """Entities without empty slots (for display)."""
    out: dict[str, Any] = {}
    if e.drivers:
        out["drivers"] = [d.get("name") for d in e.drivers]
    if e.constructors:
        out["constructors"] = [c.get("name") for c in e.constructors]
    if e.circuits:
        out["circuits"] = [c.get("name") for c in e.circuits]
    if e.race:
        out["race"] = f"{e.race.get('year')} {e.race.get('name')}"
    if e.season is not None:
        out["season"] = e.season
    if e.year_range is not None and (e.year_range.start or e.year_range.end):
        out["year_range"] = {"start": e.year_range.start, "end": e.year_range.end}
    if e.pre_race_features:
        out["pre_race_features"] = e.pre_race_features
    return out


def is_scalar(retrieval: RetrievalResult) -> bool:
    """A single aggregate row (e.g. a count, maximum or average)."""
    return not retrieval.is_graph and len(retrieval.rows) == 1


# ---------------------------------------------------------------------------
# Streamlit rendering
# ---------------------------------------------------------------------------

def render_trace(
    retrieval: RetrievalResult,
    intent: Optional[Intent],
    entities: ExtractedEntities,
    carried_slots: Optional[list[str]] = None,
    stub: bool = False,
) -> None:
    """The full retrieval trace, inside an expander under the answer."""
    with st.expander("Retrieval trace", expanded=False, icon=":material/account_tree:"):
        if stub:
            st.warning("Sample retrieval data, not the real knowledge graph.", title="Dev stub", icon=":material/science:")

        # 1. Intent + entities
        c1, c2 = st.columns([1, 2])
        c1.markdown(f"**Intent**  \n`{intent.value if intent else '—'}`")
        c1.markdown(f"**Template**  \n`{retrieval.template_name}`")
        with c2:
            st.markdown("**Extracted entities**")
            st.json(compact_entities(entities), expanded=True)
            if carried_slots:
                st.caption("Reused from the session cache: " + ", ".join(carried_slots))

        # 2. Result: graph or value
        if retrieval.is_empty:
            st.caption(":material/search_off: The query returned no rows.")
        elif retrieval.is_graph and retrieval.graph_data and retrieval.graph_data.nodes:
            render_subgraph(retrieval.graph_data)
        elif is_scalar(retrieval):
            st.markdown("**Result**")
            row = retrieval.rows[0]
            cols = st.columns(min(len(row), 4))
            for i, (k, v) in enumerate(row.items()):
                cols[i % len(cols)].metric(k, _metric_value(v))

        if retrieval.scope_note:
            st.caption(f"Scope: {retrieval.scope_note}")

        # 3. Cypher + params
        st.markdown("**Cypher query**")
        st.code(retrieval.cypher, language="cypher")
        st.markdown("**Parameters**")
        st.json(retrieval.params, expanded=True)

        # 4. Raw results
        st.markdown(f"**Raw results** ({len(retrieval.rows)} rows)")
        if retrieval.rows:
            st.dataframe(pd.DataFrame(retrieval.rows), width="stretch", hide_index=True)
        else:
            st.code("[]")


def render_subgraph(graph: GraphData) -> None:
    st.markdown("**Retrieved subgraph**")
    t_draw, t_nodes, t_edges, t_rels = st.tabs(["Drawing", "Nodes", "Edges", "Relationships"])
    with t_draw:
        fig = draw_subgraph(graph)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        if len(graph.nodes) > MAX_DRAWN_NODES:
            st.caption(f"Drawing shows the first {MAX_DRAWN_NODES} of {len(graph.nodes)} nodes; "
                       "the tables list all of them.")
    with t_nodes:
        st.dataframe(nodes_table(graph), width="stretch", hide_index=True)
    with t_edges:
        st.dataframe(edges_table(graph), width="stretch", hide_index=True)
    with t_rels:
        st.code("\n".join(graph.statements) or "(no relationship statements)", language="text")


def _metric_value(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if not v.is_integer() else f"{v:.1f}"
    return str(v)
