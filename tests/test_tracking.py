from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from training.tracking import experiment, log_metrics


class TrackingTests(unittest.TestCase):
    def test_live_metric_bridge_and_local_persistence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            run = MagicMock()
            stream = io.StringIO()
            with patch.dict('os.environ', {'SOPRANOS_STREAM_METRICS': '1'}), redirect_stdout(stream):
                log_metrics(run, path/'metrics.jsonl', 2, 65536, train_loss=3.)
            stored = json.loads((path/'metrics.jsonl').read_text())
            forwarded = json.loads(stream.getvalue().removeprefix('METRIC_JSON '))
            self.assertEqual(stored, forwarded)
            self.assertEqual(stored['optimizer_step'], 2)
            run.log.assert_called_once_with(stored)

    def test_optional_tracking_context(self):
        config = {key: {} for key in ('model','training','optimizer','pretraining')}
        config['wandb'] = {'enabled': True, 'project': 'test'}
        run = MagicMock()
        run.url, run.id, run.project = 'https://example.test/run', 'abc', 'test'
        run.__enter__.return_value = run
        init = MagicMock(return_value=run)
        with tempfile.TemporaryDirectory() as temp, patch.dict('sys.modules', {'wandb':SimpleNamespace(init=init)}):
            path = Path(temp)
            with experiment(config, path) as actual:
                self.assertIs(actual, run)
            self.assertEqual(json.loads((path/'wandb_run.json').read_text())['id'], 'abc')
        self.assertEqual(init.call_args.kwargs['save_code'], False)
        self.assertNotIn('WANDB_API_KEY', init.call_args.kwargs['config'])


if __name__ == '__main__':
    unittest.main()
