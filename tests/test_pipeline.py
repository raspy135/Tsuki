"""Unit tests for Tsuki verifiers, dream distiller, Dr. GRPO math, overlay store, and eval gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tsuki.config import DreamsConfig, GateConfig, load_config
from tsuki.dreams import distill_waking_logs
from tsuki.gate import EvalMetrics, decide_promotion, write_morning_report
from tsuki.overlay import OverlayStore
from tsuki.trainers.grpo import compute_group_advantages, dr_grpo_loss
from tsuki.verifiers import score_completion


class TestVerifiers(unittest.TestCase):
    def test_code_sandbox_pass_and_fail(self) -> None:
        task = {
            "verifier": "code_sandbox",
            "language": "python",
            "tests": "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n",
        }
        good = {"content": "```python\ndef add(a, b):\n    return a + b\n```", "finish_reason": "stop"}
        bad = {"content": "```python\ndef add(a, b):\n    return a - b\n```", "finish_reason": "stop"}
        syn = {"content": "```python\ndef add(a, b) return a + b\n```", "finish_reason": "stop"}

        r_good = score_completion(task, good)
        r_bad = score_completion(task, bad)
        r_syn = score_completion(task, syn)
        self.assertTrue(r_good.passed)
        self.assertEqual(r_good.score, 1.0)
        self.assertFalse(r_bad.passed)
        self.assertAlmostEqual(r_bad.score, 0.2)
        self.assertEqual(r_syn.score, 0.0)

    def test_rust_sandbox_pass(self) -> None:
        import shutil
        if shutil.which("rustc") is None:
            self.skipTest("rustc not installed")
        task = {
            "verifier": "code_sandbox",
            "language": "rust",
            "tests": "#[test]\nfn t_add() { assert_eq!(add(2, 3), 5); }\n",
        }
        good = {"content": "```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```", "finish_reason": "stop"}
        r = score_completion(task, good)
        self.assertTrue(r.passed, msg=r.reason)
        self.assertEqual(r.score, 1.0)

    def test_tool_schema_openai_and_xml(self) -> None:
        task = {
            "verifier": "tool_schema",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}},
                        "required": ["path", "start_line"],
                    },
                },
            }],
            "expected_tool": "read_file",
            "expected_args": {"path": "src/lib.rs", "start_line": 10},
        }
        ok_openai = {
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "src/lib.rs", "start_line": 10}'}}],
            "finish_reason": "tool_calls",
        }
        ok_xml = {
            "content": '<tool_call>\n<function=read_file>\n<parameter=path>src/lib.rs</parameter>\n<parameter=start_line>10</parameter>\n</function>\n</tool_call>',
            "finish_reason": "stop",
        }
        bad_type = {
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "src/lib.rs", "start_line": "ten"}'}}],
            "finish_reason": "tool_calls",
        }
        self.assertTrue(score_completion(task, ok_openai).passed)
        self.assertTrue(score_completion(task, ok_xml).passed)
        self.assertFalse(score_completion(task, bad_type).passed)

    def test_anti_loop_penalizes_repeats(self) -> None:
        task = {"verifier": "anti_loop"}
        loop_text = ("Let me carefully verify this step again before proceeding.\n") * 8
        r = score_completion(task, {"content": "", "reasoning_content": loop_text, "finish_reason": "stop"})
        self.assertFalse(r.passed)
        self.assertLess(r.score, 1.0)


class TestDreamsAndStore(unittest.TestCase):
    def test_dream_distiller_filters_and_dedups(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            udir = Path(td) / "ryan"
            udir.mkdir()
            rec_ok = {
                "user": "ryan",
                "request": {"messages": [{"role": "user", "content": "ok"}]},
                "signals": {"is_retry": False, "client_aborted": False, "has_loop_suspect": False, "tool_error_in_prompt": False},
            }
            rec_retry = {
                "user": "ryan",
                "request": {"messages": [{"role": "user", "content": "fix bug"}], "tools": [{"type": "function", "function": {"name": "edit"}}]},
                "signals": {"is_retry": True},
            }
            (udir / "2026-12-05.jsonl").write_text(
                "\n".join([json.dumps(rec_ok), json.dumps(rec_retry), json.dumps(rec_retry)]) + "\n",
                encoding="utf-8",
            )
            dreams = distill_waking_logs(DreamsConfig(enabled=True, waking_log_dir=td, users=["ryan"]))
            self.assertEqual(len(dreams), 1)
            self.assertEqual(dreams[0]["verifier"], "tool_schema")

    def test_dream_distiller_trims_huge_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            udir = Path(td) / "key-12345678"
            udir.mkdir()
            huge = {
                "user": "key-12345678",
                "request": {
                    "messages": [
                        {"role": "system", "content": "S" * 5000},
                        {"role": "user", "content": "old turn " + ("A" * 20000)},
                        {"role": "assistant", "content": "old reply " + ("B" * 20000)},
                        {"role": "user", "content": "latest bug report"},
                    ],
                },
                "signals": {"tool_error_in_prompt": True},
            }
            (udir / "2026-12-05.jsonl").write_text(json.dumps(huge) + "\n", encoding="utf-8")
            dreams = distill_waking_logs(DreamsConfig(enabled=True, waking_log_dir=td, users=[]))
            self.assertEqual(len(dreams), 1)
            total_chars = sum(len(str(m.get("content", ""))) for m in dreams[0]["messages"])
            self.assertLessEqual(total_chars, 8500)
            self.assertEqual(dreams[0]["messages"][-1]["content"], "latest bug report")

    def test_overlay_store_promote_rollback_and_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = OverlayStore(td)
            id1, d1 = store.new_candidate_dir("a_")
            (d1 / "overlay.safetensors").write_bytes(b"v1")
            store.promote(id1)
            self.assertEqual(store.active_id(), id1)

            id2, d2 = store.new_candidate_dir("b_")
            (d2 / "overlay.safetensors").write_bytes(b"v2")
            store.promote(id2)
            self.assertEqual(store.active_id(), id2)
            self.assertEqual(store.rollback(), id1)
            self.assertEqual(store.active_id(), id1)

            base = EvalMetrics(tasks=4, pass_rate=0.75, mean_reward=0.80, loop_rate=0.0, max_tok_rate=0.0, by_verifier={})
            better = EvalMetrics(tasks=4, pass_rate=1.0, mean_reward=1.0, loop_rate=0.0, max_tok_rate=0.0, by_verifier={})
            looping = EvalMetrics(tasks=4, pass_rate=1.0, mean_reward=0.9, loop_rate=0.25, max_tok_rate=0.0, by_verifier={})

            d_ok = decide_promotion(GateConfig(), better, base, mean_kl=0.02)
            d_bad = decide_promotion(GateConfig(), looping, base, mean_kl=0.02)
            self.assertTrue(d_ok.promoted)
            self.assertFalse(d_bad.promoted)
            rep = write_morning_report(Path(td) / "reports", id2, {"backend": "inkling2", "mean_kl": 0.02}, d_ok)
            self.assertTrue(rep.exists())

    def test_config_loads(self) -> None:
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "inkling2_smalltide.toml")
        self.assertEqual(cfg.trainer.backend, "inkling2")
        self.assertEqual(cfg.rollout.group_size, 8)
        self.assertTrue(cfg.rollout.start_cmd)
        self.assertTrue(cfg.rollout.stop_cmd)
        self.assertTrue(cfg.rollout.start_cwd)
        self.assertIn("tasks/night1_hard_coding_tool.jsonl", cfg.tasks_files)


class TestGrpoMath(unittest.TestCase):
    def test_group_advantages_filters_zero_variance(self) -> None:
        self.assertIsNone(compute_group_advantages([1.0, 1.0, 1.0, 1.0]))
        adv = compute_group_advantages([0.0, 1.0, 1.0, 0.0])
        self.assertIsNotNone(adv)
        assert adv is not None
        self.assertAlmostEqual(sum(adv), 0.0)
        self.assertAlmostEqual(adv[0], -0.5)
        self.assertAlmostEqual(adv[1], 0.5)

    def test_dr_grpo_loss_and_gradients(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this interpreter")
        new_lp = torch.tensor([-1.0, -0.5, -2.0], requires_grad=True)
        old_lp = torch.tensor([-1.0, -0.5, -2.0])
        ref_lp = torch.tensor([-1.0, -0.5, -2.0])
        loss, pg, kl, clip = dr_grpo_loss(new_lp, old_lp, ref_lp, advantage=0.5, kl_beta=0.05)
        self.assertAlmostEqual(kl, 0.0, places=5)
        self.assertAlmostEqual(pg, -0.5, places=5)
        self.assertEqual(clip, 0.0)
        loss.backward()
        self.assertIsNotNone(new_lp.grad)
        self.assertTrue(torch.all(new_lp.grad < 0))


if __name__ == "__main__":
    unittest.main()
