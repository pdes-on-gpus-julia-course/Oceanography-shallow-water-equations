"""Regression checks for scientific comparisons and vector-first exports.

Run: python -m unittest discover -s tests -p test_benchmarks.py -v
"""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks'
sys.path.insert(0, str(ROOT))
import benchmark_data as data
import plot
import matplotlib.pyplot as plt
from plot_style import DEFAULT_FORMATS, check_text_bounds, configure_style, new_figure


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = plot.dataset('first', ROOT/'data/gpu_pass_01.csv')
        cls.second = plot.dataset('second', ROOT/'data/gpu_pass_02.csv')
        configure_style()

    def tearDown(self):
        plt.close('all')

    def row(self, rows=None, ranks=1, hidden=False):
        return next(r for r in (rows or self.first) if r['experiment']=='strong_mpi'
                    and r['solver']=='base' and r['ranks']==ranks
                    and r['hide_communication']==hidden)

    def test_reference_stays_in_its_pass(self):
        row=self.row(self.second,4)
        self.assertIs(plot._reference(row,self.first+self.second,'ranks'),self.row(self.second))

    def test_size_reference_cannot_replace_strong_reference(self):
        with self.assertRaisesRegex(ValueError,'matching one-worker'):
            plot._reference(self.row(ranks=4),[r for r in self.first if r['experiment']=='size'],'ranks')

    def test_protocol_mismatch_is_rejected(self):
        reference=dict(self.row(),steps=self.row()['steps']+1)
        with self.assertRaises(ValueError):
            plot._reference(self.row(ranks=4),[reference],'ranks')

    def test_one_worker_normalization_is_exact(self):
        self.assertEqual(plot._metric(self.row(),'speedup',self.first,'ranks'),(1,1,1))
        self.assertEqual(plot._metric(self.row(),'efficiency',self.first,'ranks'),(100,100,100))

    def test_hiding_gain_uses_matched_pass_and_records_both_measurements(self):
        jobs=list(plot.figures(self.first+self.second,['hiding']))
        self.assertEqual(len(jobs),1)
        info=jobs[0][2]
        series=next(s for s in info['series'] if s['label']=='Base, first')
        off,on=self.row(ranks=4),self.row(ranks=4,hidden=True)
        self.assertAlmostEqual(series['value'][-1],100*(1-on['median_s']/off['median_s']))
        self.assertTrue(any(r['hide_communication'] for r in info['rows']))

    def test_on_curve_starts_at_measured_off_reference(self):
        chosen=plot.select(self.first,dict(solver=['base'],hiding=True))
        info=list(plot.figures(chosen,['strong_mpi'],references=self.first))[0][2]
        self.assertEqual(len(info['series']),1)
        self.assertEqual(info['series'][0]['x'],[1,2,4])
        self.assertEqual(info['series'][0]['value'][0],1)

    def test_rectangular_sweep_keeps_both_dimensions(self):
        r=self.row()
        rows=[dict(r,experiment='size',nx=32,ny=height) for height in (32,64)]
        _,fig,info=list(plot.figures(rows,['size']))[0]
        self.assertEqual([t.get_text() for t in fig.axes[0].get_xticklabels()],['32 x 32','32 x 64'])
        self.assertEqual(len(info['rows']),2)

    def test_pdf_is_default_and_vector_fonts_are_embedded(self):
        self.assertEqual(DEFAULT_FORMATS,('pdf',))
        chosen=plot.select(self.first,dict(solver=['base']))
        with tempfile.TemporaryDirectory() as directory:
            info=plot.render(chosen,['strong_mpi_runtime'],directory)
            files=list(Path(directory).iterdir())
            self.assertEqual([f.suffix for f in files],['.pdf'])
            content=files[0].read_bytes()
            self.assertTrue(content.startswith(b'%PDF-'))
            self.assertIn(b'/FontFile2',content)
            self.assertNotIn(b'/Subtype /Image',content)
            self.assertEqual(info[0]['source_sha256'].keys(),{str(ROOT/'data/gpu_pass_01.csv')})
            with self.assertRaisesRegex(ValueError,'Output exists'):
                plot.render(chosen,['strong_mpi_runtime'],directory)

    def test_measured_serial_speedup_and_reference_provenance(self):
        rows=plot.dataset('campaign',ROOT/'data/cpu_scaling.csv')
        jobs=list(plot.figures(rows,['serial_speedup_threads','serial_speedup_mpi']))
        self.assertTrue(jobs)
        for _,_,info in jobs:
            for r in info['rows']:
                self.assertAlmostEqual(r['speedup'],r['serial_reference']['median_s']/r['median_s'])
                self.assertIn(r['serial_reference']['source'],info['sources'])

    def test_visible_clipping_is_reported(self):
        fig,_=new_figure()
        fig.text(-1,.5,'Clipped label')
        with self.assertRaisesRegex(ValueError,'Text outside'):
            check_text_bounds(fig)

    def test_instrumented_samples_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'profiled_samples.csv'
            path.write_text('')
            with self.assertRaisesRegex(ValueError,'Instrumented'):
                plot.dataset('profiled',path)

    def test_timeline_keeps_grid_rank_and_hiding_modes_separate(self):
        jobs=list(plot.timeline_figures(ROOT/'data/gpu_timeline.csv',[(1024,1024)]))
        self.assertEqual(len(jobs),1)
        _,fig,info=jobs[0]
        self.assertEqual(info['rank'],0)
        self.assertEqual(info['grid'],[1024,1024])
        self.assertEqual([ax.get_title() for ax in fig.axes],['Hiding OFF','Hiding ON'])

    def test_duplicate_or_missing_repetitions_are_rejected(self):
        source=ROOT/'data/gpu_pass_01.csv'
        with source.open(newline='') as handle:
            reader=csv.DictReader(handle);fields=reader.fieldnames;rows=list(reader)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'samples.csv'
            for invalid in (rows+[rows[0]],rows[1:]):
                with path.open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fields);writer.writeheader();writer.writerows(invalid)
                with self.assertRaises(ValueError):data.load(path)


if __name__=='__main__':
    unittest.main()
