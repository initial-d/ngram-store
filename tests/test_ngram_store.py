"""Engine entry points and corpus-to-trainer protocol; fixtures are correctness only."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import platform
import shlex
import struct
import subprocess
import tempfile
import unittest

import meft_memory
import ngram_store
from ngram_store.cli import main,pack_store
from tools.prepare_fasttext_corpus import prepare_corpus

ROOT=Path(__file__).resolve().parents[1]


class CorpusTest(unittest.TestCase):
    def test_adjacent_pairs_utf8_order_line_boundaries_and_failure_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'plain.txt'; output=Path(tmp)/'pairs.txt'
            source.write_text('Alpha beta gamma delta epsilon\n记忆 查询 向量\nalone\n')
            report=prepare_corpus(source,output,words_per_line=3,lowercase=True)
            self.assertEqual(output.read_text(),'p#0 alpha\x01beta beta\x01gamma\np#0 delta\x01epsilon\np#0 记忆\x01查询 查询\x01向量\n')
            self.assertEqual((report['pair_tokens'],report['prepared_lines'],report['skipped_singletons']),(5,3,1))
            before=output.read_bytes()
            with self.assertRaises(FileExistsError):prepare_corpus(source,output)
            self.assertEqual(output.read_bytes(),before)
            bad=Path(tmp)/'bad.txt'; bad.write_text('valid words\ninvalid\x01token x\n')
            failed=Path(tmp)/'failed.txt'
            with self.assertRaises(ValueError):prepare_corpus(bad,failed)
            self.assertFalse(failed.exists())
            bad.write_text('singleton\n')
            with self.assertRaises(ValueError):prepare_corpus(bad,failed)
            self.assertFalse(failed.exists())


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.root=Path(cls.tmp.name)
        cls.library=cls.root/('rows.dylib' if platform.system()=='Darwin' else 'rows.so')
        subprocess.run(['cc','-std=c11','-O2','-fPIC','-dynamiclib' if platform.system()=='Darwin' else '-shared',
                        str(ROOT/'native/meft_rows.c'),'-lz','-o',str(cls.library)],check=True)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_old_imports_share_objects_and_all_bits_survive_cli_and_adapter_metadata(self):
        self.assertIs(ngram_store.NativeRows,meft_memory.NativeRows)
        self.assertIs(ngram_store.StructuralPlan,meft_memory.StructuralPlan)
        self.assertEqual(ngram_store.__all__,meft_memory.__all__)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root=Path(tmp); source=root/'input.f32'; bundle=root/'store'
            raw=struct.pack('<6I',0,0x80000000,0x7fc00042,0x3f800000,0,0x80000000)
            source.write_bytes(raw)
            result=pack_store(source,bundle,2,native_library=self.library,deduplicate=True,max_block_bytes=8)
            self.assertTrue(result['original_bytes_preserved'])
            self.assertEqual(result['source_sha256'],hashlib.sha256(raw).hexdigest())
            self.assertEqual(result['reconstructed_sha256'],result['source_sha256'])
            self.assertEqual(result['storage']['unique_rows'],2)
            with ngram_store.NativeRows(bundle/'table.men',self.library) as table:
                self.assertEqual(table.rows([2,1,0,2]),raw[16:24]+raw[8:16]+raw[:8]+raw[16:24])
            captured=io.StringIO()
            with contextlib.redirect_stdout(captured):main(['query','--store',str(bundle),'--ids','2','1','0','2','--hex','--native-library',str(self.library)])
            self.assertEqual(json.loads(captured.getvalue())['rows_hex'],[raw[i*8:i*8+8].hex() for i in [2,1,0,2]])
            metadata=json.loads((bundle/'embedding.json').read_text())
            self.assertEqual(metadata['shape'],[3,2]); self.assertEqual(metadata['head_sizes'],[3])
            self.assertEqual(metadata['weight_sha256'],result['source_sha256'])
            with self.assertRaises(FileExistsError):pack_store(source,bundle,2,native_library=self.library)
            bad=root/'partial.f32'; bad.write_bytes(b'123')
            with self.assertRaises(ValueError):pack_store(bad,root/'failed',2,native_library=self.library)
            self.assertFalse((root/'failed').exists())

    def test_cli_no_compress_keeps_bytes_and_rejects_structural_mode(self):
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root=Path(tmp); source=root/'input.f32'
            raw=struct.pack('<8f',1,2,0,0,1,2,3,4); source.write_bytes(raw)
            result=pack_store(source,root/'plain',2,native_library=self.library,deduplicate=True,compress=False)
            self.assertTrue(result['original_bytes_preserved'])
            self.assertFalse(result['storage']['compression'])
            self.assertEqual(result['storage']['compressed_blocks'],0)
            self.assertEqual(result['storage']['unique_rows'],3)
            with ngram_store.NativeRows(root/'plain'/'table.men',self.library) as table:
                self.assertEqual(table.rows([3,0,2,1]),raw[24:32]+raw[:8]+raw[16:24]+raw[8:16])
            with self.assertRaises(ValueError):
                pack_store(source,root/'keyed',2,native_library=self.library,keys={0:'a'},compress=False)

    def test_plan_predicts_exact_uncompressed_sizes_and_picks_fast_layout(self):
        try:import numpy as np
        except ImportError:self.skipTest('optional numpy dependency')
        from ngram_store.plan import plan_layout
        rng=np.random.default_rng(1)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root=Path(tmp)
            for name,dup in (('dup',True),('distinct',False)):
                x=rng.standard_normal((700,6)).astype('<f4')
                if dup:x[::2]=x[1]          # half the rows identical
                source=root/(name+'.f32'); x.tofile(source)
                report=plan_layout(source,6)
                self.assertEqual(report['unique_rows'],len(np.unique(x.view('V24'))))
                self.assertEqual(report['recommended'],'dedup' if dup else 'raw')
                self.assertEqual({c['layout'] for c in report['candidates']},{'raw','dedup'})
                # the duplicate distribution says where the saving comes from:
                # one group of 351 rows here (350 copies plus the original)
                groups=report['duplicates']
                self.assertEqual(groups['groups'],report['unique_rows'])
                self.assertEqual(groups['largest_group'],351 if dup else 1)
                if dup:
                    self.assertEqual(groups['saved_by_group_size'],
                                     {'2':0.0,'3-4':0.0,'5-16':0.0,'17-256':0.0,'257+':1.0})
                    self.assertEqual(groups['rows_in_largest_group'],round(351/700,6))
                    self.assertEqual(groups['top_10_groups_share_of_saving'],1.0)
                else:
                    self.assertEqual(sum(groups['saved_by_group_size'].values()),0.0)
                    self.assertEqual(groups['top_10_groups_share_of_saving'],0.0)
                for c in report['candidates']:
                    out=root/(name+'-'+c['layout'])
                    pack_store(source,out,6,native_library=self.library,deduplicate=c['layout']=='dedup',
                               compress=False,max_block_bytes=256*24)
                    self.assertEqual((out/'table.men').stat().st_size,c['bytes'])
                    self.assertIn('--no-compress',c['command'])
            sized=plan_layout(root/'dup.f32',6,prefer='size',codec='zlib',sample_blocks=4)
            self.assertEqual({c['layout'] for c in sized['candidates']},{'raw','dedup','zlib','dedup+zlib'})
            self.assertTrue(all(c['estimated'] for c in sized['candidates'] if c['lookup']=='decode'))
            captured=io.StringIO()
            with contextlib.redirect_stdout(captured):main(['plan','--input',str(root/'dup.f32'),'--dim','6'])
            self.assertEqual(json.loads(captured.getvalue())['recommended'],'dedup')
            with self.assertRaises(ValueError):plan_layout(root/'dup.f32',11)
            with self.assertRaises(ValueError):plan_layout(root/'dup.f32',0)

    def test_plan_command_packs_and_queries_paths_with_spaces(self):
        try:
            import numpy
        except ImportError:
            self.skipTest('optional numpy dependency')
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root = Path(tmp)
            source = root / "model's vectors.f32"
            output = root / "my $memory.native"
            first = struct.pack('<6f', 1, 2, 3, 4, 5, 6)
            last = struct.pack('<6f', 7, 8, 9, 10, 11, 12)
            source.write_bytes(first * 15 + last)
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main(['plan', '--input', str(source), '--dim', '6', '--output', str(output)])
            plan = json.loads(captured.getvalue())
            self.assertEqual(plan['recommended'], 'dedup')
            candidate = next(item for item in plan['candidates'] if item['layout'] == plan['recommended'])
            self.assertFalse(output.exists())
            command = shlex.split(candidate['command'])
            self.assertEqual(command[0], 'ngram-store')
            with contextlib.redirect_stdout(io.StringIO()):
                main([*command[1:], '--native-library', str(self.library)])
            self.assertEqual((output / 'table.men').stat().st_size, candidate['bytes'])
            with ngram_store.NativeRows(output / 'table.men', self.library) as table:
                self.assertEqual(table.rows([15, 0, 15]), last + first + last)

    def test_workload_aware_plan_prefers_layout_with_fewer_physical_blocks(self):
        try:import numpy as np
        except ImportError:self.skipTest('optional numpy dependency')
        from ngram_store.plan import plan_layout
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root = Path(tmp)
            first = np.arange(256 * 2, dtype='<f4').reshape(256, 2)
            source = root / 'trace.f32'; np.concatenate([first, first]).tofile(source)
            trace = root / 'trace.ids'; trace.write_text('0 256 1 257\n')
            report = plan_layout(source, 2, prefer='latency', trace=trace)
            self.assertEqual(report['recommended'], 'dedup')
            raw = next(c for c in report['candidates'] if c['layout'] == 'raw')
            dedup = next(c for c in report['candidates'] if c['layout'] == 'dedup')
            self.assertEqual(raw['trace_queries'], 4)
            self.assertEqual(raw['trace_unique_rows'], 4)
            self.assertEqual(raw['trace_blocks_touched'], 2)
            self.assertEqual(dedup['trace_physical_rows'], 2)
            self.assertEqual(dedup['trace_blocks_touched'], 1)
            self.assertEqual(report['workload_order']['baseline_blocks_touched'], 1)
            self.assertEqual(report['workload_order']['ordered_blocks_touched'], 1)
            self.assertEqual(report['workload_order']['block_reduction'], 0.0)
            self.assertIn('physical blocks', report['reason'])
            raw_store = root / 'raw.native'
            dedup_store = root / 'dedup.native'
            pack_store(source, raw_store, 2, native_library=self.library,
                       deduplicate=False, compress=False)
            pack_store(source, dedup_store, 2, native_library=self.library,
                       deduplicate=True, compress=False)
            with ngram_store.NativeRows(raw_store / 'table.men', self.library) as table:
                table.rows([0, 256, 1, 257])
                self.assertEqual(table.last_block_reads, raw['trace_blocks_touched'])
            with ngram_store.NativeRows(dedup_store / 'table.men', self.library) as table:
                table.rows([0, 256, 1, 257])
                self.assertEqual(table.last_block_reads, dedup['trace_blocks_touched'])
            with self.assertRaises(ValueError):
                plan_layout(source, 2, prefer='latency')
            bad = root / 'bad.ids'; bad.write_text('not-an-id')
            with self.assertRaises(ValueError):
                plan_layout(source, 2, trace=bad)

    def test_plan_resolves_hash_collisions_before_counting_rows(self):
        try:import numpy as np
        except ImportError:self.skipTest('optional numpy dependency')
        from ngram_store.plan import _exact_representatives
        table = np.asarray([[1, 2], [3, 4], [1, 2]], dtype='<u1')
        representatives, unique = _exact_representatives(table, np.asarray([7, 7, 7], dtype='u8'))
        self.assertEqual(unique, 2)
        self.assertEqual(representatives.tolist(), [0, 1, 0])

    def test_batch_trace_preserves_query_boundaries_and_optimizes_p95_blocks(self):
        try:import numpy as np
        except ImportError:self.skipTest('optional numpy dependency')
        from ngram_store.plan import plan_layout
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root = Path(tmp)
            first = np.arange(256 * 2, dtype='<f4').reshape(256, 2)
            source = root / 'batch.f32'; np.concatenate([first, first]).tofile(source)
            trace = root / 'batches.json'
            trace.write_text(json.dumps([[0, 256, 1], [2, 258], [3, 259]]))
            report = plan_layout(source, 2, prefer='latency', trace_bags=trace)
            self.assertEqual(report['recommended'], 'dedup')
            raw = next(c for c in report['candidates'] if c['layout'] == 'raw')
            dedup = next(c for c in report['candidates'] if c['layout'] == 'dedup')
            self.assertEqual(raw['batch_queries'], 3)
            self.assertEqual(raw['batch_p50_blocks'], 2.0)
            self.assertEqual(raw['batch_p95_blocks'], 2.0)
            self.assertEqual(dedup['batch_p95_blocks'], 1.0)
            self.assertEqual(report['workload_order']['baseline_p95_blocks'], 1.0)
            self.assertEqual(report['workload_order']['ordered_p95_blocks'], 1.0)
            self.assertIn('batch p95', report['reason'])
            with self.assertRaises(ValueError):
                plan_layout(source, 2, trace=root / 'missing.ids', trace_bags=trace)

    def test_plan_emits_executable_workload_row_order(self):
        from ngram_store.plan import plan_layout
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root = Path(tmp)
            source = root / 'rows.f32'
            source.write_bytes(struct.pack('<8f', 0, 1, 2, 3, 0, 1, 2, 3))
            trace = root / 'batches.json'
            trace.write_text(json.dumps([[0, 3], [1, 2]] * 3))
            order_file = root / 'physical-order.json'
            report = plan_layout(source, 1, output=root / 'store', prefer='latency',
                                 trace_bags=trace, max_block_bytes=8, emit_row_order=order_file)
            self.assertEqual(report['row_order'], str(order_file))
            self.assertEqual(report['workload_order']['baseline_p95_blocks'], 2.0)
            self.assertEqual(report['workload_order']['ordered_p95_blocks'], 1.0)
            self.assertEqual(report['workload_order']['block_reduction'], 0.5)
            order = json.loads(order_file.read_text())
            self.assertEqual(sorted(order), list(range(8)))
            candidate = next(item for item in report['candidates'] if item['layout'] == 'dedup-trace-order')
            self.assertEqual(candidate['row_order'], str(order_file))
            self.assertEqual(candidate['row_order_sha256'], hashlib.sha256(
                json.dumps(order, separators=(',', ':')).encode()).hexdigest())
            command = shlex.split(candidate['command'])
            with contextlib.redirect_stdout(io.StringIO()):
                main([*command[1:], '--native-library', str(self.library)])
            bundle = root / 'store'
            self.assertEqual((bundle / 'table.men').stat().st_size, candidate['bytes'])
            with ngram_store.NativeRows(bundle / 'table.men', self.library) as table:
                self.assertEqual(table.rows([0, 3]), source.read_bytes()[0:4] + source.read_bytes()[12:16])
                self.assertEqual(table.last_block_reads, 1)
            self.assertEqual(json.loads((bundle / 'store.json').read_text())['row_order_sha256'],
                             candidate['row_order_sha256'])

    def test_calibration_checks_dense_ids_block_caps_and_native_bytes(self):
        try: import numpy as np
        except ImportError: self.skipTest("optional numpy dependency")
        from ngram_store.plan import plan_layout, calibrate_layouts
        from unittest.mock import patch, PropertyMock
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root = Path(tmp)
            source = root / "bits.f32"
            # First occurrences at 0, 2, 3, 5, 6 map to dense IDs 0..4.
            bits = [0, 0, 0x80000000, 0x7fc00001, 0, 0x7fc00002, 1]
            np.asarray(bits, dtype="<u4").tofile(source)
            trace = root / "queries.json"
            trace.write_text(json.dumps([[0, 2, 0], [3, 5, 6], [4, 1], [6]]))
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main(["calibrate", "--input", str(source), "--dim", "1", "--trace-bags",
                      str(trace), "--native-library", str(self.library), "--repeats", "2",
                      "--max-block-bytes", "9"])
            result = json.loads(captured.getvalue())
            self.assertEqual(result["predicted_layout"], "dedup")
            self.assertEqual(result["trace_sha256"], hashlib.sha256(trace.read_bytes()).hexdigest())
            self.assertEqual(result["paired"]["samples"], 8)
            self.assertEqual(len(result["paired"]["raw_minus_dedup_median_ms_bootstrap95"]), 2)
            self.assertGreaterEqual(result["paired"]["dedup_faster_fraction"], 0.0)
            self.assertLessEqual(result["paired"]["dedup_faster_fraction"], 1.0)
            for name, counts, size in (("raw", [2, 3, 2, 1], 56+4*32+28),
                                       ("dedup", [1, 2, 1, 1], 56+3*32+56+20)):
                item = result["layouts"][name]
                self.assertEqual(item["samples"], 8)
                self.assertEqual(item["artifact_bytes"], size)
                self.assertEqual(item["block_reads_per_pass"], sum(counts))
                self.assertEqual(item["predicted_p95_blocks"], item["p95_blocks"])
                self.assertAlmostEqual(item["p95_blocks"], np.percentile(counts, 95))
                self.assertGreaterEqual(item["p95_ms"], item["p50_ms"])
                self.assertTrue(item["byte_exact"])
            report = plan_layout(source, 1, prefer="size", codec="zlib", trace_bags=trace,
                                 max_block_bytes=9)
            for candidate in report["candidates"]:
                actual = result["layouts"]["dedup" if "dedup" in candidate["layout"] else "raw"]
                self.assertEqual(candidate["block_rows"], 2)
                self.assertEqual(candidate["batch_p95_blocks"], actual["p95_blocks"])
                self.assertEqual(candidate["bytes"], actual["artifact_bytes"])
            with patch.object(ngram_store.NativeRows, "last_block_reads",
                              new_callable=PropertyMock, return_value=42):
                with self.assertRaisesRegex(ValueError, "raw batch 0"):
                    calibrate_layouts(source, 1, trace, self.library)
            for options in ({"repeats": 0}, {"max_block_bytes": 0}):
                with self.assertRaises(ValueError):
                    calibrate_layouts(source, 1, trace, self.library, **options)
            for invalid in ([], [[]], [[True]], [[-1]], [[7]], [[1.0]]):
                trace.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    calibrate_layouts(source, 1, trace, self.library)

    def test_calibration_adds_trace_ordered_layout_for_cooccurring_rows(self):
        from ngram_store.plan import calibrate_layouts
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root = Path(tmp)
            source = root / 'rows.f32'
            source.write_bytes(struct.pack('<8f', 0, 1, 2, 3, 0, 1, 2, 3))
            trace = root / 'batches.json'
            trace.write_text(json.dumps([[0, 3], [1, 2]] * 4))
            result = calibrate_layouts(source, 1, trace, self.library, repeats=2, max_block_bytes=8)
            self.assertIn('dedup-trace-order', result['layouts'])
            ordered = result['layouts']['dedup-trace-order']
            dedup = result['layouts']['dedup']
            self.assertEqual(ordered['predicted_p95_blocks'], 1.0)
            self.assertEqual(dedup['predicted_p95_blocks'], 2.0)
            self.assertEqual(ordered['p95_blocks'], 1.0)
            self.assertTrue(ordered['byte_exact'])
            from ngram_store.cli import pack_store
            bundle = root / 'ordered'
            metadata = pack_store(source, bundle, 1, native_library=self.library,
                                  deduplicate=True, compress=False, max_block_bytes=8,
                                  row_order=[2, 3, 0, 1, 4, 5, 6, 7])
            self.assertIsNotNone(metadata['row_order_sha256'])

    def test_packed_engine_store_opens_existing_torch_adapter(self):
        try:import torch
        except ImportError:self.skipTest('optional torch dependency')
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root=Path(tmp); source=root/'trained-fixture.f32'; source.write_bytes(struct.pack('<6f',1,2,3,4,1,2))
            bundle=root/'store'; pack_store(source,bundle,2,native_library=self.library)
            model=ngram_store.MappedEmbedding(bundle,native_library=self.library)
            try:self.assertTrue(torch.equal(model(torch.tensor([2,0,1])),torch.tensor([[1.,2.],[1.,2.],[3.,4.]])))
            finally:model.close()


if __name__=='__main__':unittest.main()
