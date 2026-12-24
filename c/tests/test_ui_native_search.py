"""ui/models.py: the Hub's models already in colibri's own format, searched, sized and downloaded."""
import hashlib
import json
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "ui"))
sys.path.insert(0, str(HERE))
import models  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
FILES = ("config.json", "tokenizer.json", "model-00001.safetensors")


def hub_row(repo, model_type="qwen3_5_moe_text", files=FILES, tags=("colibri",), **kw):
    return {"id": repo, "tags": list(tags), "config": {"model_type": model_type}, "sha": SHA, "gated": False,
            "siblings": [{"rfilename": f} for f in files], "downloads": 5, "lastModified": "2026-12-01T00:00:00Z", **kw}


def shard(tensors):
    head, at = {}, 0
    for name, size in tensors.items():
        head[name] = {"dtype": "U8", "shape": [size], "data_offsets": [at, at + size]}
        at += size
    raw = json.dumps(head).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * at


class NativeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for patch in (mock.patch.object(models, "_search_cache", {}), mock.patch.object(models, "GEO", {}),
                      mock.patch.object(models, "JOBS", {}), mock.patch.object(models, "_geo_put", side_effect=lambda key, g: g),
                      mock.patch.object(models, "roots", return_value=[self.tmp.name]),
                      mock.patch.object(models, "installed", return_value=[]),
                      mock.patch.object(models.setup_download, "hf_token", return_value=None),
                      mock.patch.object(models.setup_download, "hf_cache_dirs", return_value=[])):
            patch.start()
            self.addCleanup(patch.stop)

    def search(self, rows, q=""):
        with mock.patch.object(models, "http_json", return_value=rows) as get:
            out = models.native_search(q)
        self.url = get.call_args[0][0] if get.called else None
        return {r["repo"]: r for r in out}

    def test_the_tag_is_what_is_asked_for(self):
        self.search([], "glm 5")
        self.assertIn("filter=colibri", self.url)
        self.assertIn("search=glm+5", self.url)
        self.assertNotIn("library=", self.url)      # the Hub ignores it and answers with every model

    def test_what_an_engine_here_reads_is_told_apart(self):
        got = self.search([hub_row("a/ok"), hub_row("a/other", "minimax_m2"), hub_row("a/none", None),
                           hub_row("a/part", files=("model.safetensors",)), hub_row("a/untagged", tags=())])
        self.assertEqual(set(got), {"a/ok", "a/other", "a/none", "a/part"})
        self.assertTrue(got["a/ok"]["supported"])
        self.assertEqual(got["a/ok"]["engine"], "qwen36")
        self.assertFalse(got["a/other"]["supported"])
        self.assertIsNone(got["a/other"]["engine"])
        self.assertFalse(got["a/none"]["supported"])
        self.assertFalse(got["a/part"]["supported"])
        self.assertEqual(got["a/part"]["missing"], ["config.json", "tokenizer.json"])

    def test_the_catalog_s_own_are_left_out_under_a_new_name_too(self):
        entry = next(e for e in models.setup_catalog.CATALOG if e.revision != "main")
        got = self.search([hub_row(entry.repo), hub_row("renamed/repo", sha=entry.revision), hub_row("a/ok")])
        self.assertEqual(set(got), {"a/ok"})

    def test_an_installed_one_is_marked_even_from_the_cache(self):
        self.assertIsNone(self.search([hub_row("a/ok")])["a/ok"]["installed"])
        models.installed.return_value = [{"repo": "a/ok", "path": "/m/a-ok"}]
        self.assertEqual(self.search([])["a/ok"]["installed"], "/m/a-ok")
        self.assertIsNone(self.url)                 # the ten-minute cache answered

    def test_a_name_that_is_not_a_repository_is_refused(self):
        for repo in ("", "a", "../x", "a/b/c", "a/..", "a/b?x=1", None):
            with self.subTest(repo=repo), mock.patch.object(models.setup_download, "resolve_revision") as net:
                with self.assertRaises(ValueError):
                    models.native_repo(repo)
                net.assert_not_called()

    def repo(self, config=None):
        """a repository served from memory: patches the commit, the listing and the reads"""
        config = config or {"model_type": "qwen3_5_moe_text", "num_experts": 4, "num_experts_per_tok": 2}
        self.data = {"config.json": json.dumps(config).encode(), "tokenizer.json": b"{}",
                     "model-00001.safetensors": shard({"model.layers.0.mlp.experts.0.w": 4000, "model.norm.weight": 100}),
                     "model-00002.safetensors": shard({"model.layers.1.mlp.experts.0.w": 6000})}
        files = [{"path": n, "size": len(d), "sha256": hashlib.sha256(d).hexdigest(), "git_oid": None}
                 for n, d in self.data.items()]
        return (mock.patch.object(models.setup_download, "resolve_revision", return_value=SHA),
                mock.patch.object(models.setup_download, "list_repo_files", return_value=files),
                mock.patch.object(models, "http_json", return_value=config),
                mock.patch.object(models, "http_range", side_effect=lambda url, a, b: self.data[url.rsplit("/", 1)[1]][a:b + 1]))

    def test_sizes_come_from_every_shard_at_one_commit(self):
        rev, listing, conf, rng = self.repo()
        with rev, listing as listed, conf as cfg, rng as reads, mock.patch.object(models, "tiers_for", return_value={}) as tiers:
            got = models.native_files("a/ok")
        self.assertEqual(listed.call_args[0], ("a/ok", SHA))
        self.assertTrue(all("/%s/" % SHA in c[0][0] for c in reads.call_args_list + cfg.call_args_list))
        geometry = tiers.call_args[0][0]
        self.assertEqual((geometry["experts"], geometry["dense_active"], geometry["k"], geometry["E"]), (10000, 100, 2, 4))
        self.assertEqual(got["variants"][0]["parts"], 2)
        self.assertEqual(got["variants"][0]["bytes"], sum(map(len, self.data.values())))

    def test_no_engine_no_download(self):
        rev, listing, conf, rng = self.repo({"model_type": "minimax_m2"})
        with rev, listing, conf, rng:
            code, body = models.handle("POST", "/models/download", "", b'{"repo":"a/ok","native":true}')
        self.assertEqual(code, 400)
        self.assertIn("minimax_m2", body["error"])
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_a_download_goes_to_a_folder_with_the_owner_s_name(self):
        rev, listing, conf, rng = self.repo()

        def fetch(repo, revision, dest, files, **kw):
            self.assertEqual((repo, revision), ("a/ok", SHA))
            for f in files:
                Path(dest, f["path"]).write_bytes(self.data[f["path"]])
        with rev, listing as listed, conf, rng, mock.patch.object(models.setup_download, "download_repo", side_effect=fetch):
            code, job = models.handle("POST", "/models/download", "", b'{"repo":"a/ok","native":true}')
            self.assertEqual(code, 200)
            end = time.time() + 10
            while models.JOBS[job["id"]]["state"] not in ("done", "error") and time.time() < end:
                time.sleep(0.01)
        self.assertEqual(models.JOBS[job["id"]]["state"], "done", models.JOBS[job["id"]]["msg"])
        self.assertEqual(set(os.listdir(os.path.join(self.tmp.name, "a-ok"))), set(self.data))
        excluded = listed.call_args[1]["exclude"]   # neither code nor pickles from a stranger's repository
        for pattern in ("*.py", "*.bin", "*.pt", "*.gguf"):
            self.assertIn(pattern, excluded)


if __name__ == "__main__":
    unittest.main()
