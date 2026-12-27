"""Validate and format the aggregate Colab results, without paper text."""
import argparse
import json
from pathlib import Path


def counts(row):
    return [row[k] for k in ('tp','fp','fn','tn')]


def rates(row):
    tp,fp,fn,tn = counts(row)
    def ratio(a,b):
        return round(100*a/b,2) if b else None
    return [ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(2*tp,2*tp+fp+fn)]


def summary(row):
    return ' | '.join(str(x) for x in counts(row)+rates(row))


def format_report(result,source):
    lines = ['## Measured GPU results','',
             'Rows are percentages for precision, recall and F1. NLP uses sentences and biomedical evaluation uses projected segments.',
             '', '| Fit | Test | Epoch | Cutoff | TP | FP | FN | TN | Precision | Recall | F1 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for mode in ['joint','nlp','bio']:
        fit = result[mode]
        for target in ['nlp','bio']:
            row = fit[target]
            metric = row['metrics']
            tp,fp,fn,tn = counts(metric)
            test = source['counts'][target+'_test']
            if tp+fn!=test['positives'] or fp+tn!=test['negatives']:
                raise ValueError('Wrong split totals')
            if rates(metric)!=[metric[k] for k in ('precision','recall','f1')]:
                raise ValueError('Inconsistent rates')
            for a,b in [('cue','no_cue'),('short','long')]:
                combined = [x+y for x,y in zip(counts(row['buckets'][a]),counts(row['buckets'][b]))]
                if combined!=counts(metric):
                    raise ValueError('Invalid stratum totals')
            lines.append(f"| {mode} | {target} | {fit['epoch']} | {fit['cutoff']} | {summary(metric)} |")
    lines.extend(['','### Joint model errors','',
                  'Length and cue presence are two separate partitions of the same examples. '
                  'Short means fewer than 15 whitespace-separated words. Cue words are future, further, '
                  'next, plan, intend, will, should, needed and warranted. No threshold was selected using these strata.',
                  '', '| Test | Group | TP | FP | FN | TN | Precision | Recall | F1 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for target in ['nlp','bio']:
        for group,row in result['joint'][target]['buckets'].items():
            lines.append(f'| {target} | {group} | {summary(row)} |')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    args = parser.parse_args()
    source = json.loads(Path(__file__).with_name('source_results.json').read_text())
    print(format_report(json.loads(args.path.read_text()),source))
