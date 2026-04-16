import argparse
import math
import subprocess
import sys


def mean_confidence_interval(values):
    if not values:
        raise ValueError("No values provided")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    std = math.sqrt(variance)
    ci95 = 1.96 * std / math.sqrt(len(values))
    return mean, ci95


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--command", required=True, help="Command template containing {seed}")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--extract-prefix", default="acc=")
    args = parser.parse_args()

    values = []
    for seed in args.seeds:
        command = args.command.format(seed=seed)
        proc = subprocess.run(command, shell=True, capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)

        extracted = None
        for line in reversed(proc.stdout.splitlines()):
            if args.extract_prefix in line:
                extracted = line.split(args.extract_prefix, 1)[1].strip().split()[0]
                break
        if extracted is None:
            raise SystemExit("Failed to extract metric with prefix '{}'".format(args.extract_prefix))
        values.append(float(extracted))

    mean, ci95 = mean_confidence_interval(values)
    print("seeds={} mean={:.6f} ci95={:.6f}".format(args.seeds, mean, ci95))


if __name__ == "__main__":
    main()
