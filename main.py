"""Run the Dry Bean experiments and integrate fitted C models for evaluation."""
import argparse
from src.data import prepare
from src.experiment import cross_validate, freeze, evaluate_b, integrate_c
from src.figures import make_figures
from src.reporting import write_findings
from src.tune import train_c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['all', 'prepare', 'cv', 'freeze', 'train-c',
                                         'evaluate', 'figures', 'report', 'integrate-c'])
    parser.add_argument('--c-dir', help='Output for train-c or trusted model directory for integrate-c')
    args = parser.parse_args()
    actions = {'prepare': prepare, 'cv': cross_validate, 'freeze': freeze, 'evaluate': evaluate_b,
               'figures': make_figures, 'report': write_findings}
    if args.stage == 'all':
        for stage in ['prepare', 'cv', 'freeze', 'evaluate', 'figures', 'report']:
            print(f'=== {stage} ===', flush=True)
            actions[stage]()
    elif args.stage in {'train-c', 'integrate-c'}:
        if not args.c_dir:
            parser.error(f'{args.stage} requires --c-dir')
        if args.stage == 'train-c':
            train_c(args.c_dir)
        else:
            integrate_c(args.c_dir)
            make_figures()
    else:
        actions[args.stage]()


if __name__ == '__main__':
    main()
