"""Run B's scope only. C integration consumes fitted models without training them."""
import argparse
from src.data import prepare
from src.experiment import cross_validate, freeze, evaluate_b, integrate_c
from src.figures import make_figures
from src.reporting import write_findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['all', 'prepare', 'cv', 'freeze', 'evaluate', 'figures', 'report', 'integrate-c'])
    parser.add_argument('--c-dir', help='Trusted C delivery directory containing manifest.json and fitted .joblib pipelines')
    args = parser.parse_args()
    actions = {'prepare': prepare, 'cv': cross_validate, 'freeze': freeze, 'evaluate': evaluate_b,
               'figures': make_figures, 'report': write_findings}
    if args.stage == 'all':
        for stage in ['prepare', 'cv', 'freeze', 'evaluate', 'figures', 'report']:
            print(f'=== {stage} ===', flush=True)
            actions[stage]()
    elif args.stage == 'integrate-c':
        if not args.c_dir:
            parser.error('integrate-c requires --c-dir')
        integrate_c(args.c_dir)
        make_figures()
    else:
        actions[args.stage]()


if __name__ == '__main__':
    main()
