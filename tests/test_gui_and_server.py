"""Tests for Markov-JEV Studio interactive session and HTTP/JSON GUI server."""

from __future__ import annotations

import threading

import httpx
import numpy as np

from markov_jev.gui import MarkovJevStudioSession, create_studio_server


def test_studio_session_incident_and_nonstationary_flow() -> None:
    session = MarkovJevStudioSession(scenario="incident", seed=2026)
    init = session.get_snapshot()
    assert init["scenario"] == "incident"
    assert len(init["nodes"]) == 5
    assert init["step_count"] == 0

    # Normal steps produce valid candidate probability breakdowns
    after_steps = session.step(count=3)
    assert after_steps["step_count"] == 3
    ls = after_steps["last_step"]
    assert ls is not None
    breakdown = ls["candidates_breakdown"]
    assert len(breakdown) >= 2
    assert np.isclose(sum(c["markov_prior"] for c in breakdown), 1.0, atol=1e-4)
    assert np.isclose(sum(c["jev_likelihood"] for c in breakdown), 1.0, atol=1e-4)
    assert np.isclose(sum(c["fused_posterior"] for c in breakdown), 1.0, atol=1e-4)

    # Inject unseen novel cascade -> triggers semantic frontier expansion (5 -> 7 states)
    session.inject_context("novel_cascade", duration=3)
    after_novel = session.step(count=2)
    assert len(after_novel["nodes"]) == 7
    assert any(n["origin"] == "expanded" for n in after_novel["nodes"])

    # Live config change without losing state
    updated = session.update_config(
        {"coupling_mode": "posterior_fusion", "beta": 0.8, "plasticity_mode": "posterior_ema"}
    )
    assert updated["config"]["coupling_mode"] == "posterior_fusion"
    assert np.isclose(updated["config"]["beta"], 0.8)
    assert updated["config"]["plasticity_mode"] == "posterior_ema"

    # Switch to 16D quantitative nonstationary scenario
    ns_init = session.reset(scenario="nonstationary")
    assert ns_init["scenario"] == "nonstationary"
    assert len(ns_init["nodes"]) == 12
    session.inject_context("unseen_regime", duration=3)
    ns_after = session.step(count=2)
    assert len(ns_after["nodes"]) > 12


def test_studio_http_server_endpoints() -> None:
    server, _ = create_studio_server(host="127.0.0.1", port=0, scenario="incident")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(timeout=5.0) as client:
            r_html = client.get(f"{base}/")
            assert r_html.status_code == 200
            assert "Markov-JEV Studio" in r_html.text

            r_state = client.get(f"{base}/api/state")
            assert r_state.status_code == 200
            assert len(r_state.json()["nodes"]) == 5

            r_step = client.post(f"{base}/api/step", json={"count": 2})
            assert r_step.status_code == 200
            assert r_step.json()["step_count"] == 2

            r_cfg = client.post(
                f"{base}/api/config",
                json={"beta": 0.75, "coupling_mode": "proposal_gate"},
            )
            assert r_cfg.status_code == 200
            assert np.isclose(r_cfg.json()["config"]["beta"], 0.75)

            r_inj = client.post(
                f"{base}/api/inject",
                json={"preset": "novel_cascade", "duration": 2},
            )
            assert r_inj.status_code == 200

            r_step2 = client.post(f"{base}/api/step", json={"count": 1})
            assert r_step2.status_code == 200
            assert len(r_step2.json()["nodes"]) == 7

            r_probe = client.get(f"{base}/api/probe_server")
            assert r_probe.status_code == 200
            assert "available" in r_probe.json()

            r_reset = client.post(f"{base}/api/reset", json={"scenario": "incident"})
            assert r_reset.status_code == 200
            assert r_reset.json()["step_count"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
