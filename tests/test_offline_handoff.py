import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from company.offline_handoff import preflight, export_report, verify_manifest


class OfflineHandoffTests(unittest.TestCase):
    def test_inventory_never_spawns_gpu_or_network_by_default(self):
        with tempfile.TemporaryDirectory() as tmp, patch('subprocess.run') as run:
            result = preflight(Path(tmp))
        run.assert_not_called()
        self.assertEqual(result['status'], 'INVENTORY_ONLY')
        self.assertFalse(result['gpu_training_verified'])
        self.assertIn('torch', result['packages'])

    def test_compact_report_keeps_counts_and_excludes_raw_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'run'; source.mkdir()
            (source/'report.json').write_text(json.dumps({
                'status':'COMPLETE', 'optimizer_steps':50,
                'evals':{'math500':{'correct':867,'samples':2000,'avg_at_4':0.4335}},
                'predictions':['large private response' * 10000] * 20}), encoding='utf-8')
            (source/'model.safetensors').write_bytes(b'weight bytes')
            (source/'metrics.jsonl').write_text(''.join(json.dumps({'step':i,'loss':.3})+'\n' for i in range(80)))
            result = export_report(source, root/'out')
            self.assertLessEqual(result['archive_bytes'], 512*1024)
            report = json.loads((root/'out/summary.json').read_text())
            self.assertEqual(report['snapshots']['report.json']['evals']['math500']['correct'],867)
            self.assertEqual(report['metrics_tail'][-1]['step'],79)
            self.assertNotIn('predictions',report['snapshots']['report.json'])
            with zipfile.ZipFile(result['archive']) as archive:
                self.assertNotIn('model.safetensors',archive.namelist())
            with self.assertRaises(FileExistsError):
                export_report(source,root/'out')

    def test_report_redacts_credentials_in_json_and_log(self):
        secret = 'gh' + 'p_' + 'x'*36
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'run';source.mkdir()
            (source/'config.json').write_text(json.dumps({'api_key':secret,'steps':50}))
            (source/'train.log').write_text('Authorization: Bearer '+secret+'\nRuntimeError: failed\n')
            export_report(source,root/'out')
            contents=''.join(p.read_text() for p in (root/'out').glob('*.json'))
            contents+=(root/'out/REPORT.md').read_text()
            self.assertNotIn(secret,contents)
            self.assertIn('RuntimeError',contents)

    def test_manifest_rejects_traversal_and_detects_modified_file(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'a.txt';p.write_bytes(b'abc')
            manifest={'files':{'a.txt':{'sha256':hashlib.sha256(b'abc').hexdigest(),'bytes':3}}}
            self.assertEqual(verify_manifest(root,manifest)['status'],'PASS')
            p.write_bytes(b'abd')
            self.assertEqual(verify_manifest(root,manifest)['status'],'FAIL')
            manifest['files']['../outside']={'sha256':'0'*64,'bytes':0}
            result=verify_manifest(root,manifest)
            self.assertEqual(result['status'],'FAIL')
            self.assertTrue(any('unsafe' in x for x in result['errors']))

    def test_sparse_or_broken_run_still_yields_diagnostic_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'run';source.mkdir()
            (source/'status.json').write_text('{broken')
            (source/'train.log').write_text('Traceback\nValueError: binding path\n')
            export_report(source,root/'out')
            d=json.loads((root/'out/summary.json').read_text())
            self.assertTrue(d['warnings'])
            self.assertIn('ValueError',(root/'out/REPORT.md').read_text())

    def test_resume_assessment_is_included_with_evidence_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/'run';source.mkdir()
            (source/'resume_assessment.json').write_text(json.dumps({
                'cpu_serialization':'PASS','gpu_world_size_change':'NOT_TESTED','training_started':False}))
            (source/'RESUME_ASSESSMENT.md').write_text('GPU resume is not verified.\n')
            export_report(source,root/'out')
            d=json.loads((root/'out/summary.json').read_text())
            self.assertEqual(d['snapshots']['resume_assessment.json']['gpu_world_size_change'],'NOT_TESTED')
            self.assertIn('GPU resume is not verified',(root/'out/REPORT.md').read_text())


if __name__=='__main__':
    unittest.main()
