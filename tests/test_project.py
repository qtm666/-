"""无需 GPU 的回归测试，运行 python -m unittest discover -s tests。"""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import main
from experiments.demo import scores, top_k, viewers


class MovieExample(unittest.TestCase):
    def test_hidden_target(self):
        self.assertNotIn('甲', viewers('C'))
        self.assertEqual(viewers('A') & viewers('C'), {'乙', '丙'})
        self.assertAlmostEqual(scores()['C'], .1732, places=4)
        self.assertAlmostEqual(scores()['D'], .0525, places=4)

    def test_position(self):
        self.assertEqual(top_k('CDE', 'C', 10), (1, 1.0))
        self.assertEqual(top_k('DEC', 'C', 10), (1, .5))
        self.assertEqual(top_k('DEFGHIJKLMC', 'C', 10), (0, 0.0))


class RunDirectory(unittest.TestCase):
    def test_new_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw'
            (raw / 'Grocery').mkdir(parents=True)
            for name in ('Grocery/train.csv', 'Grocery/dev.csv', 'Grocery/test.csv',
                         'ml-1m.zip', 'Beauty.inter'):
                (raw / name).touch()
            out = Path(tmp) / 'trial'
            with patch('main.task') as task:
                main.train(raw, out, 'all')
                calls = {c.args[0]: c.args for c in task.call_args_list}
                for key in ('verify', 'plot'):
                    self.assertEqual(calls[key][calls[key].index('--source') + 1], out)
                fusion = calls['run_adaptive_fusion']
                self.assertIn(out / 'extension', fusion)
                self.assertIn(out / 'beauty_benchmark', fusion)
                self.assertIn(out / 'beauty_weighted' / 'selected_configs.json', fusion)
                with self.assertRaises(SystemExit):
                    main.train(raw, out, 'all')

    def test_missing_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'trial'
            with self.assertRaises(SystemExit):
                main.train(Path(tmp), out, 'course')
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
