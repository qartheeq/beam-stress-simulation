import os
import random
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from .app import app, frame
from .build import build, root
from .model import Case, Stream, balance, solve


class TidewayTests(unittest.TestCase):
    def test_bundle_current(self):
        self.assertEqual(build(), (root / 'Tideway.html').read_text())

    def test_archimedes(self):
        case = Case(forward_m=0, starboard_m=0)
        state = solve(case)
        for depth in state["corner_m"]:
            self.assertAlmostEqual(depth * 72 * 28 * 1.025, 6500)
        self.assertGreater(solve(Case(density=1))["draft_m"], state["draft_m"])

    def test_default_transfer(self):
        case = Stream(mode="balance")
        plan = balance(case)
        self.assertEqual(plan[0], [322.5, 52.5, 547.5, 277.5])
        for t in range(7):
            state = frame(case, t, plan)
            self.assertAlmostEqual(sum(state["tanks"]), 1200)
        self.assertAlmostEqual(state["heel_deg"], 0)
        self.assertAlmostEqual(state["trim_deg"], 0)

    def test_capacity(self):
        rng = random.Random(37)
        for _ in range(500):
            c = Case(tanks=[rng.uniform(0, 600) for i in range(4)],
                     forward_m=rng.uniform(-10, 10), starboard_m=rng.uniform(-4, 4),
                     vessel_t=rng.uniform(0, 2600))
            target, fraction = balance(c)
            end = solve(Case(**{**c.model_dump(), "tanks": target}))
            self.assertAlmostEqual(sum(c.tanks), sum(target))
            if fraction == 1:
                self.assertAlmostEqual(end["heel_deg"], 0)
                self.assertAlmostEqual(end["trim_deg"], 0)
        self.assertLess(balance(Case(tanks=(40,)*4, vessel_t=2000, forward_m=8))[1], 1)

    def test_drift(self):
        c = Stream(mode='drift')
        self.assertGreater(frame(c, 10, balance(c))['residual_m'], .3)

    def test_input(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/').status_code, 200)
            self.assertEqual(client.post('/api/solve', json={}).json()['fraction'], 1)
            for data in [{"tanks":[601]*4}, {"tanks":[0]}, {"density":0}, {"extra":2}]:
                self.assertEqual(client.post('/api/solve', json=data).status_code, 422)

    @patch.dict(os.environ, {"TIDEWAY_TOKEN":"test-only"})
    @patch("tideway.app.latest", None)
    def test_external(self):
        with TestClient(app) as client:
            data = {"forward_port_m":3.42}
            self.assertEqual(client.post('/api/readings', json=data).status_code, 403)
            result = client.post('/api/readings', json=data, headers={"Authorization":"Bearer test-only"})
            self.assertEqual(result.status_code, 202)
            with client.websocket_connect("/stream") as ws:
                ws.send_json({"mode":"external"})
                self.assertEqual(ws.receive_json()["gauge_m"], 3.42)
            with patch("tideway.app.latest", (-10, 0, 3.42)):
                c = Stream(mode="external")
                self.assertIsNone(frame(c, 0, balance(c))["gauge_m"])
