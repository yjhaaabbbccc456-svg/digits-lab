"""Regression tests for the self-contained four-model classroom demo."""
import base64
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from build_lab import read_rows
from build_studio import EPOCHS, NAMES, STUDIO, render, source, train_all

ROOT = Path(__file__).resolve().parent
HTML = STUDIO.read_text(encoding="utf-8")
DATA = json.loads(HTML.split('<script id="model" type="application/json">')[1].split('</script>')[0])
NODE = shutil.which("node")


def run_js(script, data):
    return subprocess.run([NODE, "-e", script], input=json.dumps(data), cwd=ROOT,
                          text=True, check=True, capture_output=True).stdout


class StudioTests(unittest.TestCase):
    def test_offline_export(self):
        self.assertEqual(HTML, render(DATA))
        self.assertNotIn("<script src=", HTML)
        raw, y, train, test = source()
        self.assertEqual(raw.astype("u1").tobytes(), base64.b64decode(DATA["images"]))
        self.assertEqual(y.tolist(), DATA["labels"])
        self.assertEqual((train.tolist(), test.tolist()), (DATA["train"], DATA["test"]))
        self.assertIn(DATA["start"], DATA["test"])
        self.assertEqual(y[DATA["start"]], 8)

    def test_report_and_cases(self):
        report = {int(r["id"]): r for r in read_rows("predictions") if r["direction"] == "orig"}
        hits = np.zeros(4, dtype=int)
        errors = []
        rows = read_rows("studio")
        self.assertEqual([int(r["id"]) for r in rows], DATA["test"])
        for row in rows:
            sid, label = int(row["id"]), int(row["true"])
            self.assertEqual(label, DATA["labels"][sid])
            pred = [int(row[n]) for n in NAMES]
            self.assertEqual(pred[0], int(report[sid]["basic"]))
            self.assertEqual(len(set(pred)), int(row["distinct"]))
            correct = np.array(pred) == label
            hits += correct
            if not correct.all():
                errors.append(dict(id=sid, pred=pred))
        self.assertEqual(hits.tolist(), DATA["hits"])
        self.assertEqual(errors, DATA["errors"])
        self.assertNotIn(DATA["start"], [row["id"] for row in errors])

    def test_every_training_snapshot(self):
        raw, y, train, _ = source()
        self.assertEqual(len(DATA["history"]), EPOCHS)
        with threadpool_limits(1):
            for epoch, row in enumerate(DATA["history"], start=1):
                self.assertEqual(row["epoch"], epoch)
                weights = np.frombuffer(base64.b64decode(row["weights"]), dtype="<f8")
                pos, x = 0, raw[train] / 16
                for i, (m, n) in enumerate(zip(DATA["sizes"], DATA["sizes"][1:])):
                    w = weights[pos:pos+m*n].reshape(m, n)
                    pos += m*n
                    x = x @ w + weights[pos:pos+n]
                    pos += n
                    if i < 2:
                        x = np.maximum(x, 0)
                self.assertEqual(pos, weights.size)
                exp = np.exp(x - x.max(axis=1, keepdims=True))
                p = exp / exp.sum(1, keepdims=True)
                self.assertAlmostEqual(np.mean(p.argmax(1) == y[train]), row["acc"])
                self.assertAlmostEqual(-np.log(p[np.arange(len(train)), y[train]]).mean(), row["loss"])

    @unittest.skipUnless(NODE, "Node.js 18+ required for JavaScript tests")
    def test_engine_against_python(self):
        with threadpool_limits(1):
            payload, refs = train_all()
        result = json.loads(run_js("""
          const {makeEngine}=require('./inference.js');
          const d=JSON.parse(require('node:fs').readFileSync(0,'utf8')), e=makeEngine(d);
          const rows=d.test.map(id=>{const x=e.image(id), out=e.predict(x);
             return [out.map(r=>r.winner),out.map(r=>r.p),out[0].near.map(n=>n.id),e.project(x)]});
          process.stdout.write(JSON.stringify(rows));
        """, payload))
        for key, values in zip(["labels", "probabilities", "neighbors", "projections"], zip(*result)):
            np.testing.assert_allclose(values, refs[key], atol=1e-11, rtol=1e-11)

    @unittest.skipUnless(NODE, "Node.js 18+ required for JavaScript tests")
    def test_exported_predictions_and_stress(self):
        result = json.loads(run_js("""
          const d=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
          const {makeEngine,perturb}=require('./inference.js'), e=makeEngine(d);
          const assert=require('node:assert/strict');
          assert.throws(()=>e.predict([17]),RangeError);
          const rows=d.test.map(id=>{
            const x=e.image(id);
            assert.deepEqual(perturb(x,{angle:0,scale:100,noise:0,blur:0,seed:42}),x);
            return e.predict(x).map(o=>[o.winner,Math.max(...o.p)]);
          });
          process.stdout.write(JSON.stringify([rows,require('./benchmark_studio.js')(d)]));
        """, DATA))
        for row, models in zip(read_rows("studio"), result[0]):
            for name, (digit, confidence) in zip(NAMES, models):
                self.assertEqual(int(row[name]), digit)
                self.assertAlmostEqual(float(row[name+"_max"]), confidence, places=11)
        self.assertEqual(result[1], (ROOT / "results/stress.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
