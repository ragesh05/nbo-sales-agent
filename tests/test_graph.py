import unittest
from nbo.graph import build_graph


class GraphTest(unittest.TestCase):
    def test_graph(self):
        row = dict(customer="Emily", memory=[
            dict(id="S1", dataset="marketing", text="No email"),
            dict(id="S2", dataset="care", text="Fee request")],
            guard_log=["Card blocked · no promotional consent for email"],
            experience=None, outcome=None)
        graph = build_graph(row)
        assert graph["nodes"][1]["dataset"] == "marketing"
        assert [e["label"] for e in graph["edges"]] == [
            "remembered", "blocked by", "remembered", "matched", "held"]
        row.update(experience=dict(title="Fee waiver", type="serve"), outcome="accepted")
        graph = build_graph(row)
        assert graph["edges"][-1] == {"from": "decision", "to": "experience", "label": "offered"}
        assert "accepted" in graph["nodes"][-1]["label"]
