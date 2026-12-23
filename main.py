"""一个入口管理示例、结果核验、重画图和重训。运行 python main.py -h 查看参数。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / 'experiments'
MODELS = ['LightGCN', 'DirectAU', 'nCLG', 'Alignment-only']


def task(name, *args, data=None):
    env = os.environ.copy()
    if data:
        env['RECHORUS_DATA'] = str(data)
    # 默认用同一个 Python。分开安装绘图库时可给预处理和绘图另选解释器。
    python = sys.executable
    if name in ('prepare_movielens', 'prepare_beauty', 'plot'):
        python = env.get('RECHORUS_TOOLS_PYTHON') or python
    print(f'\n[{name}]', *args, flush=True)
    subprocess.run([python, SCRIPTS / (name + '.py'), *map(str, args)],
                   env=env, cwd=ROOT, check=True)


def check(source, scope):
    task('verify', '--source', source, '--scope', scope)


def train(raw, out, scope):
    movies = raw / 'ml-1m.zip'
    beauty = raw / 'Beauty.inter'
    grocery = [raw / 'Grocery' / (s + '.csv') for s in ('train', 'dev', 'test')]
    inputs = list(grocery)
    if scope != 'smoke':
        inputs.append(movies)
    if scope == 'all':
        inputs.append(beauty)
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise SystemExit('请按 README 准备以下文件\n' + '\n'.join(missing))
    # 每轮从空目录开始，避免沿用上次训练的参数、模型或验证记录。
    if out.exists():
        raise SystemExit(f'目录已存在，换一个 --out 即可。原始记录保留在 {out}')
    if (ROOT / 'results') in out.parents:
        raise SystemExit('请将新实验放在 results 以外的目录。')
    out.mkdir(parents=True)
    data = out / 'data'
    folder = data / 'Grocery_and_Gourmet_Food'
    folder.mkdir(parents=True)
    for path in grocery:
        shutil.copyfile(path, folder / path.name)

    if scope == 'smoke':
        task('run_experiments', '--datasets', 'Grocery', '--models', *MODELS,
             '--seeds', 17, '--epochs', 1, '--output', out, data=data)
        check(out, scope)
        return

    task('prepare_movielens', '--archive', movies,
         '--output', data / 'MovieLens_1M' / 'ML_1MTOPK')
    if scope == 'all':
        task('prepare_beauty', '--input', beauty, '--output', data / 'Beauty_DirectAU',
             '--manifest-dir', out / 'beauty_benchmark')
    task('run_experiments', '--models', *MODELS, '--output', out, data=data)
    task('run_extension', '--output', out / 'extension', data=data)
    if scope == 'all':
        benchmark = out / 'beauty_benchmark'
        linear = out / 'beauty_linear'
        weighted = out / 'beauty_weighted'
        task('run_beauty_benchmark', '--output', benchmark, data=data)
        task('run_beauty_linear', '--benchmark', benchmark, '--output', linear, data=data)
        task('run_beauty_linear', '--degree-weighted', '--fuse-nclg',
             '--benchmark', benchmark, '--output', linear, '--weighted-output', weighted, data=data)
        task('run_beauty_walk', '--output', out / 'beauty_walk', data=data)
        task('run_adaptive_fusion', '--course-checkpoints', out / 'extension',
             '--beauty-checkpoints', benchmark, '--linear-selection', weighted / 'selected_configs.json',
             '--output', out / 'adaptive_fusion', data=data)
    check(out, scope)
    task('plot', '--source', out, '--out', out / 'figures', '--scope', scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action')
    actions.add_parser('demo', help='用虚构的观影记录计算排名指标')
    for name, help_text in [('check', '核对逐次记录和汇总'), ('plot', '用指定的记录重画报告图')]:
        command = actions.add_parser(name, help=help_text)
        command.add_argument('--source', type=Path, default=ROOT / 'results')
        scopes = ['course', 'all'] + (['smoke'] if name == 'check' else [])
        command.add_argument('--scope', choices=scopes, default='all')
        if name == 'plot':
            command.add_argument('--out', type=Path, help='新建绘图目录，默认在结果目录旁新建同名加 _figures 的目录')
    command = actions.add_parser('run', help='从原始数据重训，输出到全新目录')
    command.add_argument('--raw', type=Path, default=ROOT / 'raw')
    command.add_argument('--out', type=Path, required=True)
    command.add_argument('--scope', choices=['smoke', 'course', 'all'], default='course')
    args = parser.parse_args()
    if args.action == 'demo':
        task('demo')
    elif args.action == 'run':
        train(args.raw.resolve(), args.out.resolve(), args.scope)
    elif args.action == 'plot':
        source = args.source.resolve()
        out = args.out.resolve() if args.out else source.with_name(source.name + '_figures')
        if out.exists():
            raise SystemExit(f'{out} 已存在，请用 --out 指定新目录。')
        check(source, args.scope)
        task('plot', '--source', source, '--out', out, '--scope', args.scope)
    elif args.action == 'check':
        check(args.source.resolve(), args.scope)
    else:
        check(ROOT / 'results', 'all')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode)
