from triage.agents.supervisor import make_supervisor
from triage.schemas import Route


class FixedRouter:
    def __init__(self, choice):
        self.choice = choice
        self.calls = 0

    def invoke(self, _):
        self.calls += 1
        if isinstance(self.choice, Exception):
            raise self.choice
        return Route(next=self.choice)


def test_fixed_order_without_llm():
    sup = make_supervisor(None)
    assert sup({"done": []})["next"] == "classifier"
    assert sup({"done": ["classifier"]})["next"] == "retriever"
    assert sup({"done": ["classifier", "retriever"]})["next"] == "drafter"
    assert sup({"done": ["classifier", "retriever", "drafter"]})["next"] == "FINISH"


def test_step_limit_forces_finish():
    router = FixedRouter("classifier")
    out = make_supervisor(router, max_steps=8)({"steps": 8, "done": []})
    assert out == {"next": "FINISH", "steps": 9}
    assert router.calls == 0


def test_needs_human_short_circuits():
    assert make_supervisor(FixedRouter("drafter"))({"status": "needs_human", "done": []})["next"] == "FINISH"


def test_never_draft_before_retrieving():
    assert make_supervisor(FixedRouter("drafter"))({"done": []})["next"] == "classifier"
    assert make_supervisor(FixedRouter("drafter"))({"done": ["classifier"]})["next"] == "retriever"


def test_no_finish_without_draft_and_no_repeats():
    assert make_supervisor(FixedRouter("FINISH"))({"done": ["classifier"]})["next"] == "retriever"
    assert make_supervisor(FixedRouter("classifier"))({"done": ["classifier"]})["next"] == "retriever"


def test_router_error_falls_back():
    out = make_supervisor(FixedRouter(RuntimeError("timeout")))({"done": ["classifier"]})
    assert out["next"] == "retriever"
