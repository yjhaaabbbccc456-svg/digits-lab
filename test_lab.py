"""把离线演示与报告的逐行预测、近邻编号和平方距离进行比对。"""
import json
import shutil
import subprocess
import unittest

from build_lab import PAGE, TAG, encode_data, read_rows


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = PAGE.read_text(encoding="utf-8")
        cls.payload = html.split(TAG)[1].split("</script>")[0]
        cls.engine = html.split('<script id="classifier">')[1].split("</script>")[0]

    def test_embedded_data(self):
        self.assertEqual(json.loads(self.payload), encode_data())

    @unittest.skipUnless(shutil.which("node"), "完整跨语言核对需要 Node.js 18 或更高版本")
    def test_all_votes(self):
        # 直接执行页面中的同一份分类器，输入只有编号、划分、标签和图像。
        check = r"""
        const d=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
        const lab=buildClassifier(d);
        const rows=[];
        for(const id of d.test) {
          const raw=lab.image(id);
          d.directions.forEach((dir,g)=>{
            const answers=lab.classify(lab.shift(raw,g));
            const row={id,dir};
            for(const [m,r] of Object.entries(answers)){
              row[m]=r.winner;
              row[m+'_near']=r.near.map(v=>[v.id,d.directions[v.g],v.label,v.d]);
            }
            rows.push(row);
          });
        }
        process.stdout.write(JSON.stringify(rows));
        """
        payload = json.loads(self.payload)
        del payload["correct"]
        raw = subprocess.check_output(["node", "-e", self.engine + check],
                                      input=json.dumps(payload), text=True, timeout=90)
        lookup = {(r["id"], r["dir"]): r for r in json.loads(raw)}
        self.assertEqual(len(lookup), 3240)
        for table, models in [("predictions", ("basic", "axial")),
                              ("extension_predictions", ("top3", "eight"))]:
            for row in read_rows(table):
                key = (int(row["id"]), row["direction"])
                for model in models:
                    self.assertEqual(lookup[key][model], int(row[model]), (key, model))
                    if table == "predictions":
                        self.assert_neighbors(lookup[key], row, model, model, "dir")
        for row in read_rows("changed_votes"):
            key = (int(row["id"]), row["direction"])
            self.assert_neighbors(lookup[key], row, "top3", "short", "view")
            self.assert_neighbors(lookup[key], row, "eight", "full", "view")

    def assert_neighbors(self, output, row, model, prefix, view_field):
        refs = []
        for rank in (1, 2, 3):
            k = f"{prefix}_{rank}_"
            refs.append([int(row[k+"id"]), row[k+view_field],
                         int(row[k+"label"]), int(row[k+"d2"])])
        self.assertEqual(output[model+"_near"], refs, (row["id"], row["direction"], model))


if __name__ == "__main__":
    unittest.main()
